# GPU Hardware Profiles & Auto-Probe Reference

`gpu-kernel-opt` is strictly hardware-agnostic. Never hardcode SM count, L2 cache size, memory bandwidth, or Tensor Core ISA assumptions inside optimization prompts or scripts. Instead, load a named preset, pass `--auto-gpu`, or supply a calibrated `--hw-profile <file.json>`.

---

## 1. Architecture Cards (Built-In Presets in `whitebox_diff.py floor`)

| Preset Key | Architecture & Example GPU | SMs / L2 / SMEM | Peak DRAM BW (Theo / Meas D2D) | Peak Compute (BF16 / FP8 / FP4) | Primary Tensor Core & Async Copy ISA | Critical Architectural Gotchas |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `rtx5060ti_sm120` | **Consumer Blackwell (`sm_120a`)**<br>RTX 5060 Ti 16 GB (GB206) | `36` SMs<br>`32 MiB` L2<br>`~101 KB` SMEM | `448.0 GB/s` GDDR7<br>`382.94 GB/s` D2D (85.5%) | `48.97 TF` BF16<br>`168.84 TF` 2× FP8 (`QMMA.SF`)<br>`352.75 TF` NVFP4 (`OMMA.SF`) | Warp-level `mma.sync` (`HMMA`, `QMMA.SF` `kind::mxf8f6f4`, `OMMA.SF` `kind::mxf4nvf4`) + `ldmatrix` (`LDSM`) + TMA (`UTMALDG`) + `setmaxnreg` | **NO `tcgen05` (UMMA), NO `wgmma`, NO TMEM!** Standard FP8 `QMMA` is 1× (`~101 TF`), whereas block-scaled MXF8 `QMMA.SF` unlocks 2× (`~169 TF`). `36` SMs makes wave quantization sharp on medium shapes. |
| `h100_sm90` | **Hopper (`sm_90a`)**<br>H100 SXM5 80 GB (GH100) | `132` SMs<br>`50 MiB` L2<br>`228 KB` SMEM | `3350.0 GB/s` HBM3<br>`~2950 GB/s` D2D | `989.0 TF` BF16<br>`1979.0 TF` FP8<br>*(no native FP4)* | Warpgroup `wgmma.mma_async` (`GMMA`/`QGMMA`) + TMA (`UTMALDG`) + `setmaxnreg` + Cluster DSMEM | Requires 128-thread warpgroups (`4` warps) for `wgmma`; persistent warp-specialized producer/consumer split with `mbarrier` + TMA multicast across CTA clusters. |
| `b200_sm100` | **Datacenter Blackwell (`sm_100a`)**<br>B200 SXM 192 GB (GB100) | `148` SMs<br>`126 MiB` L2<br>`228 KB` SMEM + `256 KB` TMEM | `8000.0 GB/s` HBM3e<br>`~7000 GB/s` D2D | `2250.0 TF` BF16<br>`4500.0 TF` FP8<br>`9000.0 TF` FP4 | CTA/2-CTA `tcgen05.mma` (UMMA) + TMEM (`tcgen05.ld`/`st`) + TMA (`UTMALDG`) + `mbarrier` | Accumulators live in dedicated **Tensor Memory (TMEM)**, freeing register file pressure; 2-CTA collaborative MMA doubles operand reuse. Distinct from consumer `sm_120`. |
| `rtx4090_sm89` | **Ada Lovelace (`sm_89`)**<br>RTX 4090 24 GB (AD102) | `128` SMs<br>`72 MiB` L2<br>`100 KB` SMEM | `1008.0 GB/s` GDDR6X<br>`~880 GB/s` D2D | `165.2 TF` BF16 (FP32 acc)<br>`330.3 TF` BF16 (FP16 acc)<br>`660.6 TF` FP8 (FP16 acc) | Warp-level `mma.sync` (`HMMA`/`QMMA`) + `ldmatrix` (`LDSM`) + `cp.async` (`LDGSTS`) | **No TMA, no `wgmma`, no `setmaxnreg`, no native FP4.** Large `72 MiB` L2 makes Cold-L2 flush buffer (`>= 192 MiB`) essential to avoid L2 residency illusions. FP32 accumulation is 0.5× rate of FP16 accumulation on consumer Ada. |

---

## 2. Auto-Probing & Calibrating Any New GPU

When moving to an unlisted GPU (e.g., RTX 5090 `sm_120`, RTX Pro 6000 Blackwell, L40S, A100, H200):

1. **Auto-Probe Live Hardware**:
   ```bash
   python3 ./scripts/whitebox_diff.py floor --auto-gpu --op gemm --m 4096 --n 4096 --k 4096 --dtype bf16
   ```
   `--auto-gpu` queries live device properties (`nvidia-smi` / `libcudart`) for GPU name, compute capability, SM count, and L2 size, matching the closest preset or computing conservative defaults.

2. **Measure Real Empirical Ceilings (Recommended Once Per Machine)**:
   - **Empirical DRAM D2D Bandwidth**: Run a vectorized `float4`/`uint4` D2D copy over `>= 4x L2` bytes; record as `dram_bw_gbs` (empirical D2D is typically `85–90%` of datasheet theoretical BW).
   - **Empirical Compute Ceilings**: Run `cuBLASLt` (or vendor BLAS) on `4096^3` for each target precision (`BF16`, `FP8`, `FP4`) under Cold-L2 to capture boost-clock sustained TFLOPS (`peak_bf16_tf`, `peak_fp8_tf`, `peak_fp4_tf`).
   - **Save as Custom Profile JSON** and pass `--hw-profile /path/to/my_gpu.json`:

```json
{
  "name": "Custom GPU Profile",
  "arch": "sm_120a",
  "sm_count": 36,
  "l2_mib": 32.0,
  "dram_bw_gbs": 448.0,
  "dram_bw_eff_gbs": 382.94,
  "peak_fp32_tf": 24.5,
  "peak_bf16_tf": 48.97,
  "peak_fp16_tf": 48.97,
  "peak_fp8_tf": 168.84,
  "peak_fp4_tf": 352.75
}
```

3. **Cold-L2 Flush Buffer Sizing Rule**:
   - Always size `ColdL2Flusher` to **`max(64 MiB, 3 * l2_mib)`**:
     - RTX 5060 Ti (`32 MiB` L2) → `96 MiB`
     - H100 (`50 MiB` L2) → `150–192 MiB`
     - RTX 4090 (`72 MiB` L2) → `216–256 MiB`
     - B200 (`126 MiB` L2) → `384 MiB`
