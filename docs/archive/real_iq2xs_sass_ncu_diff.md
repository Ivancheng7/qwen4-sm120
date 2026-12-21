# White-Box SASS + NCU Coordinate Audit: Real `Qwen4-35B-A3B-UD-IQ2_XS` Decode & `PP512` Prefill vs `ik_llama.cpp`

- **Skill Followed**: `gpu-kernel-opt` 4-Beat White-Box Telemetry Workflow (Beat 1 Physical Floor → Beat 3 Bilateral SASS+NCU Diff & Amdahl Triage)
- **Hardware**: NVIDIA GeForce RTX 5060 Ti (`sm_120` / GB206, 36 SMs, 32.0 MiB L2, `448.0 GB/s` GDDR7 peak / `382.94 GB/s` measured D2D, `48.97 TF` BF16 / `168.84 TF` 2× FP8)
- **Model**: Real `$QWEN4_BENCH_DIR/models/Qwen4-35B-A3B-UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf` (40 layers + 248,320 `lm_head`, excluding MTP `blk.40`)
- **Targets Compared**:
  - **Ours**: `$QWEN4_ROOT/build/run_qwen4_real` (zero-cuBLAS, `libcudart`-only) — Decode **`58.0–59.2 tok/s`** (`16.90–17.24 ms/tok` boost CUDA Graph), `PP512` **`408.5 tok/s`** (`1,253.3 ms`)
  - **Champion**: `$QWEN4_BENCH_DIR/engines-main/ik_llama.cpp/build/bin/llama-bench` (`-ngl 99 -fa 1 -fmoe 1 -gr 1 -dple`) — Decode **`95.97 tok/s`** (`10.42 ms/tok`), `PP512` **`1,439.4 tok/s`** (`355.7 ms`)
- **Safety**: All NCU/GPU captures serialized under `flock /tmp/gpu_5060ti.lock`; `$QWEN4_BENCH_DIR` untouched; `oom_kill = 0`.

---

## 1. Beat 1 — Exact Real GGUF Active-Bytes Inventory & Physical Speed-of-Light Roofline Floor

Parsed directly from the real `Qwen4-35B-A3B-UD-IQ2_XS` GGUF tensor header (`40` layers + `output.weight`, `top_k = 8/256` active routed experts per decode token + `30×` GDN FP32 state read/write):

| Weight / State Category | Tensors | Total VRAM (MB) | Decode-1 Active (MB) | Decode-1 Share | Decode-1 GFLOPs |
|---|---:|---:|---:|---:|---:|
| **`Q6_K` (`Attn_GDN` 498.9 + `LM_Head` 417.2 + `HC/Router` 68.8)** | 151 | 984.88 | **984.88** | **40.5%** | 2.401 |
| **`Q5_K` (`30× attn_qkv_gate`)** | 30 | 519.05 | **519.05** | **21.4%** | 1.510 |
| **`Q8_0` (`Shared MoE` 133.7 + `HC/PLE` 95.0 + `Attn_GDN` 94.7)** | 232 | 323.37 | **323.37** | **13.3%** | 0.609 |
| **Routed MoE (`IQ2_S` 150.5 + `IQ2_XS` 116.4 + `IQ3_XXS` 51.4)** | 120 | 10,183.77 | **318.24** | **13.1%** | 2.013 |
| **`30×` GDN FP32 Recurrent State (R+W, `32×128×128×4B×2`)** | 30 | 62.91 | **125.83** | **5.2%** | 0.100 |
| `F32` + `BF16` + `F16` (Norms / HC / PLE / Router) | 347 | 159.18 | **159.18** | **6.5%** | 0.086 |
| **GRAND TOTAL (Decode-1 / `PP512`)** | **910** | **12,233.15** | **2,430.55** | **100.0%** | **6.719** (`PP512`: `3,440.1`) |

### Physical Speed-of-Light Floors (`scripts/whitebox_diff.py floor --hw-preset rtx5060ti_sm120`)

| Regime | Logical Bytes | Algo FLOPs | AI (FLOP/B) | Ridge Point | `t_mem_us` (D2D / Theo) | `t_comp_us` | **`t_floor_us`** | **SoL Ceiling** | Ours Actual (`Headroom`) | `ik_llama.cpp` (`Headroom`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Decode-1 (`T=1`)** | `2,430.55 MB` | `6.72 GF` | `2.76` | `127.9` (BF16) | `6,347 µs` (`5,425 µs`) | `137 µs` | **`6.35 ms`** | **`157.5 tok/s`** | `16.90 ms` (**`2.66×`**, `37.6%` SoL) | `10.42 ms` (**`1.64×`**, `60.9%` SoL) |
| **`PP512` (BF16 TC `48.97 TF`)** | `12,233.15 MB` | `3,440.1 GF` | `281.2` | `127.9` | `31.95 ms` (`27.31 ms`) | `70.25 ms` | **`70.25 ms`** | **`7,288 tok/s`** | `1,253.3 ms` (**`17.84×`**, `5.6%` SoL) | `355.7 ms` (**`5.06×`**, `19.8%` SoL) |
| **`PP512` (2× FP8 TC `168.8 TF`)** | `12,233.15 MB` | `3,440.1 GF` | `281.2` | `440.9` | `31.95 ms` (`27.31 ms`) | `20.38 ms` | **`31.95 ms`** | **`16,027 tok/s`** | `1,253.3 ms` (**`39.23×`**, `2.5%` SoL) | `355.7 ms` (**`11.13×`**, `9.0%` SoL) |

> **Critical Beat-1 Insight**: On Decode-1, all 3 routed MoE quant types combined (`IQ2_S + IQ2_XS + IQ3_XXS`) are only **`13.1%` (`318.2 MB`)** of total traffic (plus `133.7 MB` shared `Q8_0` = **`451.9 MB`** total MoE), whose physical memory floor is only **`1.18 ms`** at `382.94 GB/s`! Yet as Beat 3 proves below, our MoE kernels currently consume **`57.0%` (`12.12 ms` base / `~9.6 ms` boost)** of total Decode time — running at just **`37.3 GB/s` (`9.7%` of D2D ceiling)**!

---

## 2. Exact Per-Kernel Amdahl Breakdown of `build/run_qwen4_real` (Zero-Replay Single-Pass NCU)

Captured across **all 40 layers + 248K `lm_head`** using zero-replay single-pass `ncu --metrics gpu__time_duration.sum,launch__grid_size,launch__block_size` (locked NCU base clock — zero WDDM launch jitter!).

### 2.1 Decode-1 (`T = 1`, `961` GPU Kernel Launches, Total = `21.263 ms` base ≈ `16.90 ms` boost)

| Rank | Kernel Symbol (`kernels/qwen4_real_kernels.cu`) | Launches | Sum (ms) | **Amdahl Share** | Avg (µs) | Grid / Block | Eff. DRAM BW |
|---:|---|---:|---:|---:|---:|---|---:|
| **1** | **`moe_gate_up_silu_kernel<IQ2_XS, IQ2_XS>` (`<17, 17>`)** | 24 | **4.166** | **19.6%** | 173.60 | `1152 / 128` | **~41–55 GB/s** (`12.4%` peak!) |
| **2** | **`moe_gate_up_silu_kernel<IQ2_S, IQ2_S>` (`<22, 22>`)** | 16 | **3.730** | **17.5%** | 233.10 | `1152 / 128` | **~40 GB/s** (`10.5%` peak!) |
| **3** | **`moe_down_reduce_kernel<IQ2_S>` (`<22>`)** | 24 | **3.369** | **15.8%** | 140.36 | `512 / 128` | **~32.4 GB/s** (`7.3%` peak!) |
| **4** | **`native_gguf_gemv_kernel<Q6_K>` (`<14>`, 150 layers + 1 LMHead)** | 150 + 1 | **2.918 + 1.166** | **19.2%** (`13.7% + 5.5%`) | 19.45 / 1165.5 | `2048` / `62080` | `195 GB/s` (layers) / `358 GB/s` (LMHead) |
| **5** | **`native_gguf_gemv_kernel<Q5_K>` (`<13>`, 30× GDN QKV+Gate)** | 30 | **1.770** | **8.3%** | 59.00 | `3072 / 128` | `293 GB/s` (`76.6%` D2D) |
| 6 | `native_q8_0_widek_gemv_kernel` (`HC down` + `Q8_0` small-N) | 111 | 0.943 | 4.4% | 8.50 | `260 / 128` | `~101 GB/s` |
| 7 | `moe_down_reduce_kernel<IQ3_XXS>` (`<18>`) | 16 | 0.859 | 4.0% | 53.67 | `512 / 128` | `~70 GB/s` |
| 8 | All remaining small kernels (`router`, `shexp_gate`, `HC`, `GDN`, `QSA`) | 589 | 2.342 | 11.0% | 3.98 | various | — |

> **Decode Amdahl Verdict**:
> - **All 4 MoE `IQ2_XS`/`IQ2_S`/`IQ3_XXS` kernels = `12.124 ms` (`57.0%` of total Decode time!)** while reading only `451.9 MB` (`37.3 GB/s` aggregate!). Fixing them to match `ik_llama.cpp`'s **`323–350 GB/s`** slashes MoE from **`12.12 ms → ~1.4–1.8 ms`** (**saving `~10.5 ms` base / `~8.4 ms` boost**), immediately launching Decode from **`58–59 tok/s → ~108–118 tok/s`** (beating `ik_llama.cpp`'s `95.97 tok/s`)!
> - **Secondary Decode wins (`~1.5–2.0 ms` more)**: `Q6_K` layer GEMVs (`2.918 ms`, scalar byte loads -> `Q8_1` `dp4a` + 32-bit loads), `Q5_K` (`1.770 ms` vs `ik_llama.cpp`'s `1.41 ms`), and `Q8_0` (`0.943 ms`) can push Decode to **`~120–130 tok/s`**.

### 2.2 `PP512` Prefill (`9,246` GPU Kernel Launches across `--bench-pp 512` chunks, Total = `2,895.62 ms` base)

| Rank | Kernel Symbol | Launches | Sum (ms) | **Amdahl Share** | Avg (µs) | Grid / Block | Root Bottleneck |
|---:|---|---:|---:|---:|---:|---|---|
| **1** | **`moe_gate_up_grouped_kernel<IQ2_S, IQ2_S>` (`<22, 22>`)** | 64 | **908.09** | **31.4%** | 14,188.9 | `32768 / 128` | Divergent `__constant__` LUT + scalar 4-tok FMA (0 MMA!) |
| **2** | **`moe_gate_up_grouped_kernel<IQ2_XS, IQ2_XS>` (`<17, 17>`)** | 96 | **834.42** | **28.8%** | 8,691.9 | `32768 / 128` | Divergent `__constant__` LUT + scalar 4-tok FMA (0 MMA!) |
| **3** | **`native_q8_0_widek_gemv_kernel` (`HC down_inject [8192→260]`)** | 322 | **449.24** | **15.5%** | 1,395.2 | `66560 / 128` | **Un-promoted GEMV!** Still runs per-token scalar `Q8_0` GEMV on `PP512` instead of TC MMA! |
| **4** | **`moe_down_grouped_kernel<IQ2_S>` (`<22>`)** | 96 | **265.33** | **9.2%** | 2,763.8 | `131072 / 128` | Divergent `__constant__` LUT + scalar 1-tok `atomicAdd` loop (0 MMA!) |
| **5** | **`moe_down_grouped_kernel<IQ3_XXS>` (`<18>`)** | 64 | **174.47** | **6.0%** | 2,726.1 | `131072 / 128` | Divergent `__constant__` LUT + scalar 1-tok `atomicAdd` loop (0 MMA!) |
| 6 | `gemm_bf16_v5_mma_kernel` (ALL 1,488 dense+shared TC GEMMs) | 1,488 | 115.97 | 4.0% | 77.9 | `256 / 128` | Already fast BF16 Tensor Core! |
| 7 | `dequant_gguf_kernel<Q5_K/Q6_K/Q8_0>` + `cast_bf16/f32` | 4,456 | 70.52 | 2.4% | 15.8 | various | Minor (`2.4%` total!) |
| 8 | `gdn_prefill_wb_fused_kernel<0>` | 120 | **4.88** | **0.2%** | 40.7 | `32 / 352` | Already blazing fast! |

> **`PP512` Amdahl Verdict (For `@sass-nvfp4`)**:
> - **Top-5 kernels = `90.9%` of ALL `PP512` time!** (`75.4%` in the 4 scalar MoE grouped kernels + **`15.5%` hiding in `native_q8_0_widek_gemv_kernel`** for `hc_down_inject` `[8192→260]`!).
> - Replacing **MoE (`75.4%`)** with fast tile-dequant-to-BF16/FP8 (using `__device__ const` LUTs, NEVER `__constant__`!) → **Tensor Core MMA** (batched grouped GEMM over active experts) AND promoting **`hc_down_inject` `Q8_0` (`15.5%`)** to **`dequant_q8_0 → BF16/FP8 TC MMA`** cuts `PP512` from **`1,253 ms` (`408 tok/s`) → `~150–200 ms` (`2,500–3,400+ tok/s`)**, crushing `ik_llama.cpp`'s `1,439 tok/s` by **~2×**!

---

## 3. Beat 3 — Bilateral Champion Diff: Ours `moe_gate_up_silu<IQ2_XS>` vs `ik_llama.cpp` `fused_mul_mat_vec_q<IQ2_XS>`

Captured with full 34-metric `ncu --cache-control all` + `cuobjdump`/`ncu --page source --print-source sass` via `scripts/whitebox_diff.py diff`:

### 3.1 NCU Hardware Coordinates & Warp Stall Flip

| Coordinate | Ours `moe_gate_up_silu<IQ2_XS>` | Ours `moe_down_reduce<IQ2_S>` | Champion `ik_llama.cpp` `fused_mmvq<IQ2_XS>` | Gap / Ratio (`IQ2_XS`) |
|---|---:|---:|---:|---:|
| **Effective DRAM Bandwidth** | **54.7 GB/s** (`12.40%`) | **32.4 GB/s** (`7.30%`) | **350.2 GB/s** (`79.38%` peak / **`91.4%` D2D!**) | **`6.40×` higher BW!** |
| **Warp Insts / MB of Weights** | **`762 K` inst/MB** (`5.41M / 7.10MB`) | — | **`422 K` inst/MB** (`72.48M / 171.71MB`) | **`1.81×` fewer insts/MB!** |
| SM Compute Throughput (%) | 80.97% | 67.60% | 55.13% | Ours is compute/stall-choked! |
| L1TEX Hit Rate (%) | 95.35% | — | 97.47% | Both LUTs fit L1 — **ours fails in `__constant__`!** |
| Achieved Occupancy (%) | 79.04% (`47` regs) | 63.00% (`64` regs) | 46.71% (`80` regs, `1` warp/CTA) | High occ didn't save us from `LDC` stall! |
| SMEM / Block | 0 B | 0 B | 0 B | Neither needs SMEM for LUT |
| **Stall: `short_scoreboard`** | **`81.62%`** | **`91.80%`** | **`9.05%`** | **`+72.6 pp` (`9×–10×` worse!)** |
| **Stall: `long_scoreboard`** | `13.40%` | `5.40%` | **`28.37%`** | Champion is properly DRAM-bound! |
| **Stall: `lg_throttle`** | `0.31%` | `0.20%` | **`18.59%`** | Champion saturates LSU global load queue! |
| Stall: `mio_throttle` / `wait` | `1.20%` / `1.35%` | `0.30%` / `1.10%` | `11.29%` / `9.77%` | — |

### 3.2 Exact Static SASS Instruction Mix Diff (`IQ2_XS` Gate+Up+SiLU)

| SASS Coordinate | Ours `moe_gate_up_silu<17, 17>` | `ik_llama.cpp` `fused_mmvq<17, 1, 1>` | Architectural Root Cause |
|---|---:|---:|---|
| **SASS Fingerprint** | `FMA\|LDG\|SHFL\|NONE\|0SPILL` | `FMA\|LDG\|BAR+SHFL\|NONE\|0SPILL` | `l1_dist=0.2344`, `cos=0.9617` |
| **Total Static Insts** | **616** | **432** | **`1.43×` leaner inner loop** |
| **`IDP.4A.S8.S8` (`__dp4a`)** | **0** | **16** | **4× int8 MACs per instruction on `Q8_1` activations!** |
| **`LDG.E.64.CONSTANT` (Global L1 LUT)** | **0** | **16** | **`__device__ const` `iq2xs_grid` + `ksigns64` via L1TEX (`97.5%` hit, NO constant-cache serialization!)** |
| **`LDC.64` (Divergent `__constant__`)** | **6** (`c_iq2xs_grid[q16&511]`) | 6 (uniform kernel args only) | **ROOT CAUSE #1: Per-lane `LDC.64 c[0x3][R]` serializes up to 32× per warp → `81.6%–91.8%` `short_scoreboard`!** |
| `FFMA` / `FADD` / `FMUL` | **`51 FFMA` + `23 FADD` + `17 FMUL`** | **`3 FFMA.FTZ` + `21 FADD.FTZ` + `27 FMUL.FTZ`** | **`17×` fewer `FFMA`s** (`dp4a` does all inner MACs in INT32!) |
| **`I2F` / `I2FP` Conversions** | **`28`** (`16 I2F.S16` + `10 I2F.U8` + `6 I2FP`) | **`2`** (`I2FP.F32.S32` at sub-block scale only!) | **`14×` fewer int→float conversions!** |
| **`FSEL` + `POPC` (Sign Unpack)** | **`16 FSEL` + `2 POPC`** | **`0 FSEL` + `0 POPC`** | Replaced by `ksigns64` LUT + **`__vsub4(g ^ s, s)`** (`LOP3` + `VIADD`/`IADD3`)! |
| `SHFL.BFLY` (Warp Reduction) | **20** | **10** | **`2×` fewer shuffles** |
| `LDG.E.S8` / `LDG.E.U16` / `LDG.E.128` | `16` / `20` / `4` (FP32 `x`) | `0` / `11` / `0` (`Q8_1` `x` is 4× smaller!) | `Q8_1` cuts activation traffic 4× |
| Spills (`LDL` + `STL`) / Stack | **0 / 0 B** | **0 / 0 B** | Both 0-spill |

### 3.3 Exact `ik_llama.cpp` Coordinates for `Q5_K` & `Q6_K` Dense Decode (Secondary Wins)

| Layer Op (`T=1`, NCU base clock) | Ours (`run_qwen4_real`) | `ik_llama.cpp` (`llama-bench`) | Key Coordinate Difference |
|---|---:|---:|---|
| `Q5_K` `[2048→12288]` (`30× attn_qkv_gate`) | `59.00 µs` (`1.770 ms` total) | `30.53 + 16.42 = 46.95 µs` (`1.409 ms` total) | `mul_mat_vec_q<13, 1, 4>`: `Q8_1` `dp4a`, 4 warps/CTA (`blk=(32,4,1)`) cooperatively splitting K |
| `Q6_K` `[256→8192]` (`80× hc_up`) | `~14–19 µs` (`native_gguf_gemv<14>`) | **`7.17–8.45 µs`** (`mul_mat_vec_q_short_rows<14, 1>`) | 32-bit `get_int_b2` loads + `Q8_1` `dp4a` instead of our scalar 1-byte `ql[lane]` + `I2F` + `FFMA` |
| `Q8_0` `[8192→260]` (`80× hc_down_inject`) | `8.50 µs` (`0.943 ms` total) | `7.84–8.29 µs` (`mul_mat_vec_q<8, 1, 4>`) | Already near-parity on Decode (`Q8_1` `dp4a` saves ~10–15%) |

---

## 4. Exact Actionable Optimization Checklist

### For `@real-weights` (Decode `58 → 105–125+ tok/s`, crushing `ik_llama.cpp` `95.97 tok/s`):
1. **[P0 — +45 to +55 tok/s!] Eliminate `__constant__` LUT Divergence (`81.6% / 91.8% short_scoreboard`)**:
   - Move `c_iq2xs_grid[512]`, `c_iq2s_grid[1024]`, `c_iq3xxs_grid[256]`, and a new `ksigns64[128]` (pre-expanded `uint64_t` 8-byte `0x00`/`0xFF` even-parity sign masks!) from `__constant__` to **`__device__ const` global arrays loaded via `__ldg()`** (`LDG.E.64.CONSTANT`, L1TEX cached, zero constant-cache serialization!).
2. **[P0 — +10 to +15 tok/s!] Switch `IQ2_XS` / `IQ2_S` / `IQ3_XXS` (and `Q6_K`/`Q5_K`/`Q8_0`) Decode GEMV to `Q8_1` + `__dp4a` (`IDP.4A.S8.S8`)**:
   - Pre-quantize the 1-token activation vector `x` (`2048` floats -> `64` `block_q8_1` = `2.3 KB`, takes **`1.4 µs`**!) once before MoE Gate+Up (and once on `inter [9, 512]` -> `144` `block_q8_1`, **`1.5 µs`** before MoE Down!).
   - In `IQ2_XS` / `IQ2_S` / `IQ3_XXS`, replace `dot8_signed_bytes` (`I2F` + `FSEL` + `FFMA`) with branchless `uint32_t g_l = __vsub4(grid_l ^ sgn_l, sgn_l); sum = __dp4a(g_l, u0, sum);` — cutting dynamic instructions per MB by **1.81×** and eliminating `28 I2F` + `16 FSEL` + `2 POPC`!
   - Use **`VDR = 2`** (8 threads per 256-weight superblock = 32 weights/thread, 1 warp covers **1,024 weights/iter** = only 2 iterations for `K=2048`, 1/4 the `d`/scale loads!).
   - Keep `moe_gate_up_silu` + `moe_down_reduce` fused (`1` launch each for all 8 routed + 1 shared expert, inside the single 40L+LMHead CUDA Graph!), and overlap SSD PLE `pread` with Layer 0 GPU compute.
3. **[P1 — +10 to +15 tok/s!] Vectorize `Q6_K` & `Q5_K` (`19.2% + 8.3%` of Decode)**:
   - Upgrade `dot_row_q6_k` (currently 1-byte `ql[lane]` + `I2F`!) and `dot_row_q5_k` to `Q8_1` `__dp4a` with 32-bit `uint32_t` loads (and `short_rows` specialization for `K=256` `hc_up`).

### For `@sass-nvfp4` (`PP512` Prefill `408 → 2,500–3,500+ tok/s`, crushing `ik_llama.cpp` `1,439 tok/s`):
1. **[P0 — 75.4% of `PP512`!] Replace Scalar `moe_{gate_up,down}_grouped_kernel` with Grouped Tensor Core MMA**:
   - Never use `__constant__` for `iq2xs_grid`/`iq2s_grid`/`iq3xxs_grid` (use `__device__ const` `__ldg` or SMEM copy inside dequant!).
   - Bucket active tokens per expert (`0..255`), dequantize expert weights into a compact reusable BF16 (or 2× FP8) tile buffer in StaticArena (`<= 32–64 MiB`), and execute **Tensor Core `mma.sync` (`HMMA.16816.F32.BF16` or `QMMA.SF.16832` 2× FP8)** for experts with sufficient tokens + fast `__ldg`+`dp4a` multi-token path for tiny-count experts!
2. **[P0 — 15.5% of `PP512`!] Promote `hc_down_inject` (`Q8_0 [8192 → 260]`) out of `native_q8_0_widek_gemv_kernel` into TC MMA**:
   - Currently `322` calls to `native_q8_0_widek_gemv_kernel` burn **`15.5%`** of `PP512` (`3.9×` more than all 1,488 `gemm_bf16_v5_mma` calls combined!). Dequantizing `Q8_0 [260, 8192]` (`4.26 MB` BF16) → TC MMA cuts that `15.5%` to **`< 0.5%`**!
3. **[P1] Raise prefill chunk size from `128` to `512`** (`RuntimeArena::kMaxBatch = 512`) so `PP512` executes in **1 single pass** instead of `4 × 128` chunks (4× higher expert-bucket occupancy for MoE TC MMA and 4× fewer dense dequant launches!).
