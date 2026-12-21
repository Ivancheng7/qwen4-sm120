# Qwen4-35B-A3B Decode P1–P7 Optimization — Independent Iron Judge Verification Report

- **Hardware**: NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120a`, 36 SMs, 32.0 MiB L2, 16,310.6 MiB VRAM, D2D Ceiling `382.94 GB/s`)
- **Environment**: WSL2 Ubuntu 26.04 (15 GiB Host RAM), `CUDA_HOME=/usr/local/cuda-12.8` (`nvcc 12.8.93`), `CUDAHOSTCXX=/usr/bin/g++-14`, `-arch=sm_120a`, `-j1`, serialized via `flock /tmp/gpu_5060ti.lock`
- **Role**: Independent read-only `verifier` (all builds, `ptxas -v`, `nm -u`, SHA-256 checks, PyTorch FP32 referee, and GPU benchmarks independently executed from scratch)
- **Overall Verdict**: **ALL GATES PASS (P1, P2-1/2/3/4, P3, P4, P6, P7, Integrated Wave-2 40L Decode, and PyTorch 4L Judge)**

---

## 1. Executive Scorecard (BEFORE vs AFTER — Independent Iron Judge Re-Benchmarks)

### 1.1 End-to-End 40-Layer Qwen4-35B-A3B System (`bench_moe_system --only-5.5` & `bench_mtp_verify`)

| Workload (40 Unique Layers, 10,240 Unique Q2_G32 Experts, Zero cuBLAS) | BEFORE | AFTER (Iron Judge) | Speedup / Gain | Gate |
|---|---:|---:|---:|:---:|
| **40L Decode TG128 (`d=0`)** | 190.77 tok/s (`5.24 ms/tok`) | **231.11 tok/s** (`4.33 ms/tok`) | **+21.1%** (`-910 us/tok`) | PASS |
| **40L Decode TG128 (`d=512`)** | 187.40 tok/s (`5.34 ms/tok`) | **228.41 tok/s** (`4.38 ms/tok`) | **+21.9%** (`-960 us/tok`) | PASS |
| **40L Decode TG128 (`d=2048`)** | 181.28 tok/s (`5.52 ms/tok`) | **224.03 tok/s** (`4.46 ms/tok`) | **+23.6%** (`-1,060 us/tok`) | PASS |
| **40L Decode TG128 + Real `O_DIRECT` Engram (`d=512`, 9.835 GiB NVMe)** | 113.19 tok/s (`8.83 ms`, wait `3,397.6 us`) | **207.64 tok/s** (`4.82 ms`, wait `337.9 us`) | **+83.4% (1.83x)** | PASS |
| **40L Kernel Launches / Token** | `572` launches/tok | **`362` (`d=0`) / `372` (`d=512, 2048`)** | **`-200` to `-210` launches** | PASS |
| **40L Prefill PP512 / PP2048 (Tensor Core `mxf4nvf4`)** | 5,446.6 / 5,461.3 tok/s | **5,445.6 / 5,466.9 tok/s** | **0 regression** | PASS |
| **40L Real MTP `T=3` Code/JSON (`d=512`, `alpha=0.80, U=11`)** | 229.04 tok/s (`T=1` Wave-2) | **291.27 tok/s** (`Adaptive K`, `100% K=2`) | **1.27x** (**breaks 255 t/s wall!**) | PASS |
| **40L Real MTP `T=3` English Prose (`d=512`, `alpha=0.70, U=14`)** | 229.04 tok/s (`T=1` Wave-2) | **233.20 tok/s** (`Adaptive K`, `100% K=2`) | **1.02x** | PASS |
| **40L Real MTP `T=3` Mixed CN/EN/Code (`d=512`, `alpha=0.55, U=18`)** | 229.04 tok/s (`Forced K=2`: 194.41) | **219.42 tok/s** (`Adaptive K`, `7% K=2`) | **0.96x** (avoids `-15.1%` drop) | PASS |
| **40L Real MTP `T=3` High-Entropy Math (`d=512`, `alpha=0.35, U=24`)** | 229.04 tok/s (`Forced K=2`: 145.99) | **228.55 tok/s** (`Adaptive K -> K=0`) | **1.00x (`+0.21% <= 1%` ovhd)** | PASS |

### 1.2 Per-Track Micro-Kernel & Subsystem Scorecard (Cold-L2 Graph Unless Noted)

| Track | Kernel / Component | BEFORE | AFTER (Iron Judge) | Speedup / Savings | Accuracy Gate |
|---|---|---:|---:|---:|---|
| **P1** | `EngramAsyncOpt` Cold 0% Hit (1024x 4KiB `O_DIRECT`) | 2,684.3 us (Serial QD=1) | **463.1 us** (`io_uring QD=16`, min `328.6 us`) | **5.80x** (`PthreadPool16`: `623.6 us`, 4.30x) | **BIT-EXACT** (`0` bit diff, all 3 backends) |
| **P1** | `EngramAsyncOpt` Overlap behind L0–1 (540 / 325 us) | `+2,696.5 / +2,685.4 us` | **`+149.5 / +112.6 us`** (0%-hit: `+129.4 us`) | **18.0x–23.8x** lower added latency | **BIT-EXACT**, `O_DIRECT=YES`, `stalls=0` |
| **P1** | `EngramAsyncOpt` 16-Miss H2D DMA Submission | 171.4 us (17x fragmented) | **47.4 us** (1x batched `4,240 B`) | **3.62x** | **BIT-EXACT** |
| **P1** | `EngramAsyncOpt` Pass-2 Multi-Turn L1 (64 vs 512 MiB) | 94.54% hit (`1.78 MiB` SSD) | **99.44% hit** (`0.18 MiB` SSD, `151.7 us/tok`) | **10x less SSD I/O**, `14.04 GiB` free VRAM | **BIT-EXACT**, `VmHWM=126.0 MiB` |
| **P2-1** | `hc_inject_rmsnorm_mix_fused` (`T=1`, 2->1 launch) | `5.57` Rot / `6.66` Flsh / `3.29` Warm us | **`2.31` Rot / `4.08` Flsh / `1.92` Warm us** | **2.41x / 1.63x / 1.71x** (`-40` to `-79` launches) | **BIT-EXACT** (`vsSeq=0.0, InPlace=0.0, vsFP64 cos=0.999997`) |
| **P2-2** | `gdn_wa_wb_gemv_fused` (30L, 2->1 launch, 64 CTAs) | `8.19` Cold / `4.92` Rot (`54.1 GB/s`) | **`4.10` Cold / `1.86` Rot (`143.0 GB/s`)** | **2.00x / 2.64x** (`-122.9 us` Cold, `-30L`) | PASS (`cos=1.0000000` vs v3, `0.9999990` vs FP64) |
| **P2-3** | `gdn_decode_fused_gated` (30L, 2->1 launch) | `12.29 us` (ungated `10.18 us`) | **`10.24 us`** (min `10.08 us`) | **1.20x** (`-61.4 us` 30L, `-30L`) | PASS (`cos=0.99999861` vs FP64, **0-bit-diff** state) |
| **P2-4** | `qsa_rope_qk_kv_append_fused` (10L, 3->1 launch) | `6.18` Cold / `2.72` Warm us | **`4.10` Cold / `1.28` Warm us** | **1.51x / 2.13x** (`-20.8 us` 10L, `-20L`) | **BIT-EXACT** (`0-bit-diff` on Q, K, k_cache, v_cache) |
| **P3** | `moe_decode_q2g32_grouped_fused` (`--only-p3`, 8.85 MB) | `47.07 us` (`188.1 GB/s`, 49.1% D2D) | **`30.75 us`** (min `30.50 us`, **`287.97 / 290.38 GB/s`**, 75.2% D2D) | **1.53x** (`-653 us/40L`, + optional `-40L` HC inject) | PASS (FP64 oracle `max_abs=0.001915, cos=0.9999988`) |
| **P4** | `moe_router_gemv_topk8_fused` (`[256, 2048]`, 64 CTAs) | `13.44` Unf / `5.91` prev Rot; `10.27` Flsh | **`5.50` Rot (`191.3 GB/s`) / `8.18` Flsh / `2.81` Warm us** | **2.44x vs Unf / 1.25x Flsh** (`-83.6 us/40L`) | PASS (`0/32768` mismatch, `max_w_err=1.19e-7, cnt=0`) |
| **P6** | `qsa_sparse_decode` (`d=0`, `kv=1`, 10L) | `6.11 us` (SIMT `sk=1`) | **`4.10 us`** (TC DirectOut 1-launch) | **1.49x** (`-20.2 us`, `-10L`) | PASS (`max=0.00000, cos=1.0000000`) |
| **P6** | `qsa_sparse_decode` (`d=512`, 10L) | `14.34` Cold / `10.12` Rot us | **`10.24` Cold / `4.92` Rot (`217.0 GB/s`)** | **1.40x / 2.06x** | PASS (`max=0.00020, cos=0.9999986`) |
| **P6** | `qsa_sparse_decode` (`d=2048` dense, 10L) | `30.70` Cold / `27.37` Rot us | **`16.40` sk12 (`256.7 GB/s`) / `15.74` Rot (`267.5 GB/s`)** | **1.87x / 1.74x** (beats `torch.compile 25.18 us`) | PASS (`max=0.00012, cos=0.9999986`) |
| **P6** | `qsa_sparse_decode` (`d=2048` sparse 16K, 10L) | `26.59 us` (SIMT `sk=36`) | **`18.46 us`** (TC `sk=18`, `228.0 GB/s`) | **1.44x** (`-81.3 us/10L`) | PASS (`max=0.00011, cos=0.9999987`) |
| **P7** | `gemm_nvfp4_w4a16_t3_repacked` LM Head `[248320, 2048]` | `687.84 us` (`T=1`) | **`719.78 us`** (`T=3`: **1.05x lat, 2.87x tok/s, 397.4 GB/s**) | **2.87x** weight reuse | **BIT-EXACT** (`max_abs=0.000000, cos=1.0000000`) |
| **P7** | `gdn_decode_t3_fused` + 30L Rewind (`61.875 MiB`) | `20.13 us` (`3x T=1`) | **`14.34 us`** (`1.40x`, `292.6 GB/s`) | **1.40x** (3x -> 1x state DRAM traffic) | **0-BIT-DIFF** (`n_acc=1,2,3`, `byte_diff=0` across `61.875 MiB`) |
| **P7** | `moe_decode_q2g32_t3_fused` (`U=8 / 11 / 14 / 18 / 24`) | `81.8–83.6 us` (`3x T=1`) | **`63.46 / 65.54 / 77.41 / 83.63 / 93.89 us`** | **1.29x / 1.25x / 1.08x / 0.98x / 0.89x** | PASS (`max_abs <= 0.000977, cos=1.0000000`) |

---

## 2. Hard Red-Line Audits

### 2.1 Zero 3rd-Party Core Library Check (`nm -u` & `ldd`)
All core `.o` files and the static core library `$QWEN4_ROOT/build/libqwen4_sm120.a` were audited via:
```bash
nm -u <obj/lib> | grep -iE 'cublas|cudnn|cutlass|flashinfer|uring'
```
- `engram_async_opt.o` (`P1`): **CLEAN** (0 matches; uses raw Linux `<linux/io_uring.h>` syscalls + `Threads` + `libcudart` only; `ldd bench_engram_opt` links only `libstdc++`, `libm`, `libgcc_s`, `libc`, static `cudart`).
- `gdn_kernels.o`, `qsa_kernels.o` (`P2-2/3/4`, `P6`): **CLEAN** (0 matches).
- `fusion_kernels.o` (`P4`, `P2-1`): **CLEAN** (0 matches).
- `qwen4_engine.o` & `$QWEN4_ROOT/build/libqwen4_sm120.a` (`P3`, Wave-2): **CLEAN** (0 matches).
- `mtp_verify.o` (`P7`): **CLEAN** (0 matches).

### 2.2 `ptxas -v` Zero-Spill Gate (`-arch=sm_120a`, `0 B stack / 0 spill stores / 0 spill loads`)
Every single entry kernel across all modified/added `.cu` files compiled with `-arch=sm_120a -O3 --ptxas-options=-v -Xcompiler=-Wall,-Wextra` passed with **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** and **0 user-code warnings**:

| Source File | Key Entry Kernels | Registers | Barriers | Shared Mem | Stack / Spills |
|---|---|---:|---:|---:|:---:|
| `kernels/engram_async_opt.cu` | `engram_scatter_gather_out_kernel` / `_inject_kernel` | 20 / 46 | 1 / 1 | 0 B | **0 / 0 / 0** |
| `kernels/gdn_kernels.cu` | `gdn_wa_wb_gemv_fused_kernel<4>` / `gdn_decode_fused_kernel<1,1,1>` | 64 / 48 | 1 / 0 | 256 / 0 B | **0 / 0 / 0** |
| `kernels/qsa_kernels.cu` | `qsa_rope_qk_kv_append_fused` / `qsa_sparse_decode_tc<0/1>` / `_reduce` | 40 / 102–105 / 45 | 0 / 1 / 0 | 0 B | **0 / 0 / 0** |
| `kernels/fusion_kernels.cu` | `moe_router_gemv_topk8_fused` / `hc_inject_rmsnorm_mix_fused_2048` | 40 / 80 | 1 / 1 | 552 / 208 B | **0 / 0 / 0** |
| `kernels/qwen4_engine.cu` | `moe_decode_q2g32_grouped_fused_kernel` (all 18 kernels checked) | 54 (10–127 all) | 1 | 4096 B | **0 / 0 / 0** |
| `kernels/mtp_verify.cu` | **40/40 kernels** (`nvfp4_tn`: 72–128r, `gdn_tn`: 48–79r, `moe_t3`: 26–80r, `hc_inject_rmsnorm_mix_t3`: 80r, `qsa_t3`: 117–120r) | 20–128 | 0–1 | 0–12288 B | **0 / 0 / 0** |

### 2.3 PyTorch FP32 4-Layer Super-Block Judge (`verify/verify_4layer.py`)
Executed on Wave-2 `build/bench_moe_system --verify-4layer /tmp/qwen4_verify_4l_judge` (`4L x 4 steps = 16 routing decisions`, 3x GDN + 1x QSA + 4x NVFP4 MoE, `H=2048, I=512, E=256, top_k=8, HC=4`):

| Layer | Type | Router Top-8 Exact | Attn/Seq `cos` | MoE `cos` | `R_out [4x2048]` `max_abs` (tol) | `R_out` `cos` (`>= 0.99998`) | Gate |
|---|---|---:|---:|---:|---:|---:|:---:|
| Layer 0 | GDN | **4/4** | `0.9999874` | `0.9999893` | `0.009155` (`0.0581`) | **`0.9999969`** | PASS |
| Layer 1 | GDN | **4/4** | `0.9999809` | `0.9999778` | `0.017835` (`0.0730`) | **`0.9999941`** | PASS |
| Layer 2 | GDN | **4/4** | `0.9999748` | `0.9999731` | `0.024818` (`0.0839`) | **`0.9999919`** | PASS |
| Layer 3 | QSA | **4/4** | `0.9999951` | `0.9999300` | `0.032741` (`0.0897`) | **`0.9999891`** | PASS |
| **Total** | **3 GDN + 1 QSA** | **16/16 (100%)** | — | — | — | **All >= 0.9999891** | **OVERALL: PASS** |

### 2.4 Full Stage 5.1–5.5 & Stage 4.1–4.5 Regressions, Memory & OOM Safety
- **Stage 4 (`bench_fusion`)**: `4.1=PASS | 4.2=PASS | 4.3=PASS | 4.4=PASS | 4.5=PASS | OVERALL=PASS`.
- **Stage 5 (`bench_moe_system`)**: `5.1=PASS | 5.2=PASS | 5.3=PASS | 5.4=PASS | 5.5=PASS | P3=PASS` (`5.1-A 50.75 us / 313.95 GB/s`, `5.1-B 134.93/153.09/150.93 TF`, `5.1-C 456.70 us`, `5.2 436.40 us`, `5.4 342.74 us / 378.60 GB/s / 0-BIT-DIFF`).
- **Memory & OOM**:
  - Wave-2 40L (`5.5`): Total GPU VRAM `12.62 / 15.93 GiB` (`StaticArena 10.40 GiB` + `512 MiB` Engram L1, **`3.31 GiB` free headroom**), Host `VmRSS=127.1 MiB` (Peak `159 MiB <= 512 MiB`).
  - P7 40L MTP (`bench_mtp_verify`): Total GPU VRAM `11.33 / 15.93 GiB` (`<= 14.5 GiB`), Host `VmRSS=166.8 MiB / VmHWM=263.5 MiB` (`<= 512 MiB`).
  - P1 Engram (`bench_engram_opt`): `O_DIRECT=YES`, Host `VmRSS=122.9–126.0 MiB / VmHWM=126.0 MiB` (`<= 512 MiB`).
  - `/sys/fs/cgroup/init.scope/memory.events`: **`oom=0`, `oom_kill=0`, `oom_group_kill=0`** across every single build and benchmark run.
  - `LEARNING_TREE.md` and `$QWEN4_BENCH_DIR`: Untouched.

---

## 3. Iron Judge Defect Caught & Verified Fixed During Wave-2 Integration

During final integration verification, re-linking `bench_mtp_verify` (P7) against the newly accelerated Wave-2 `build/libqwen4_sm120.a` exposed a genuine regression:
- **Failure**: Wave-2 accelerated `40L Standard T=1 Decode` from `4.674 ms/tok (213.96 tok/s)` to `4.358 ms/tok (229.45 tok/s)`. Against the faster `T=1` denominator, `AdaptiveMtpController`'s 2-round probe (which also had a false-positive re-enable on `acc_d=2` then `acc_d=0` -> `2/3 >= 0.55`) pushed High-Entropy Math (`alpha=0.35, U=24`) steady-state `K=0` overhead from `+0.83%` to **`+1.15% > 1.0%`**, failing `[P7 OVERALL RESULT]: FAILED`.
- **Fix by `@opt-mtp` (#20)** & Independent Re-Verification: Early-exit probe on `acc_d==0`, require `probe_eval_sum >= 4` (`>= 3/4`) to re-enable `K=2`, bounded `2x` probe backoff, plus `L2::256B` prefetch & fused `hc_inject_rmsnorm_mix_t3_shared_h_kernel` (`-40` launches/verify).
- **Verified Post-Fix Result**: High-Entropy Math `K=0` overhead dropped to **`+0.21% <= 1.0%`** (`228.55` vs `229.04 tok/s`), Code/JSON improved to **`291.27 tok/s`**, Regime Switch (`Code -> Math -> Code`) **PASS**, and **`[P7 OVERALL RESULT]: ALL PASS`**.

---

## 4. Byte-for-Byte WSL2 <-> Windows SHA-256 Sync Inventory (17/17 Identical)

Every deliverable file in `$QWEN4_ROOT` matches `<repo-root>` byte-for-byte:

| File | Track / Owner | Verified SHA-256 (WSL2 == Windows) |
|---|---|---|
| `include/qwen4_sm120/engram_async_opt.cuh` | P1 (`opt-engram`) | `a3865da0481614f4bd5386b66c25767eb2a6e853cd9963ba9a5faa1e5d8e3512` |
| `kernels/engram_async_opt.cu` | P1 (`opt-engram`) | `e066969803ebffd287fc746a59f28399f0fced075f467de1a056a5d4a6e5ac9b` |
| `bench/bench_engram_opt.cu` | P1 (`opt-engram`) | `e9ff8985b971eee9cc86f0edaeb4fb8a871af58898b1ce78aae358deb3389b10` |
| `include/qwen4_sm120/sequence.cuh` | P2-2/3/4, P6 (`opt-seq`) | `b0bbdbde145ceec89f1168ea23c66fcf8eba3af32b88054a8428cfb6b1450259` |
| `kernels/gdn_kernels.cu` | P2-2/3 (`opt-seq`) | `2297cb7e8c84037ba01e01408e64f455db5170481c42c007bdb0cf01ead46efa` |
| `kernels/qsa_kernels.cu` | P2-4, P6 (`opt-seq`) | `984dd231c88cc97c684512504927072ec243d81a264d174a7a37e7221ba02ab9` |
| `bench/bench_sequence.cu` | P2-2/3/4, P6 (`opt-seq`) | `ad856465b59558daed87881843fa26dccc8a8e5ff5497c8725cab1072f181388` |
| `include/qwen4_sm120/fusion.cuh` | P4, P2-1 (`opt-fusion`) | `307e8d10c516cbd51b4c6231c3bc650e747a69e8abc15133b69043ebd1337f34` |
| `kernels/fusion_kernels.cu` | P4, P2-1 (`opt-fusion`) | `d1f27725b6bd1d36a224b09ba0e083b9b09bfeaae667ab8eefedcaffb9afb610` |
| `bench/bench_fusion.cu` | P4, P2-1 (`opt-fusion`) | `296a8c2060b638468e9beb3794e05cdb029fb7036d7515b801e7d288e6d46b34` |
| `include/qwen4_sm120/mtp_verify.cuh` | P7 (`opt-mtp`) | `8868cae5d323014d07eb1797494e5cd428e539d78c94b5e86fc5567641b626f5` |
| `kernels/mtp_verify.cu` | P7 (`opt-mtp`) | `7a5b77d14329afd80cc3a39bfbfbe916eca8f3fc470211f95aa8fccf46a3c3a6` |
| `bench/bench_mtp_verify.cu` | P7 (`opt-mtp`) | `2a65993588939950d9f5e58468b3e81b5f9951aa59a2aa529e6a47d3fcedd27c` |
| `kernels/qwen4_engine.cu` | P3, Wave-2 (`opt-moe`) | `0aff55a095b39a38db5ffed22c5afc4c8dd99b99fdb07ec3ce1c19049bcb757f` |
| `include/qwen4_sm120/moe_system.cuh` | P3, Wave-2 (`opt-moe`) | `aa9411c3dd1f1d12c1d47e986098e4028aa60decb61b690b1482f51d80501d46` |
| `bench/bench_moe_system.cu` | P3, Wave-2 (`opt-moe`) | `fa0ab33d0f1c89ad78cb1c77c359b553c5868aee4f151bd2ae1959208d208e43` |
| `CMakeLists.txt` | Wave-2 (`opt-moe`) | `1a98e53259acca0fc4c38ebf5237dff640b280e2315313ebaa3e232d27ad234f` |
