# `.q4sm120 v2` Specification — `2 KB SMEM E8P_G64` Spherical Lattice (`2.125 bpw`) & Official `blk.40` Real MTP Head Contract

> **Target Architecture**: NVIDIA Blackwell Consumer (`sm_120a`, RTX 5060 Ti 16 GB)  
> **Code & Prototype Files**:
> - [`kernels/q4sm120_e8p_v2.cuh`](../../kernels/q4sm120_e8p_v2.cuh) & [`kernels/q4sm120_e8p_v2.cu`](../../kernels/q4sm120_e8p_v2.cu) (`libcudart`-only, `0 B stack / 0 spill`)
> - [`bench/bench_q4sm120_e8p_v2.cu`](../../bench/bench_q4sm120_e8p_v2.cu)
> - [`scripts/pack_q4sm120_v2_proto.py`](../../scripts/pack_q4sm120_v2_proto.py)

---

## 1. Motivation: Closing the Final v1 PPL Gap AND Funding Real Trained `blk.40` MTP

Official 40-layer zero-trust verification of `.q4sm120 v1` (`qwen4-35b-a3b.q4sm120`) proved:
- Pure-PyTorch FP32 vs CUDA parity is **`1.0000` Router Overlap@8 across Layers 0..20** (`t=0` LM-Head `cos = 0.999997`), confirming zero engine or packer bugs.
- The **sole source** of the remaining `+14.84%` PPL delta (`5.790` vs `UD-IQ2_XS` `5.042`) is the 64 middle-layer uniform 2-bit scalar `HQ2_G32` expert matrices (`2.500 bpw`, `9.65–9.71 dB` SQNR).
- Meanwhile, Qwen4-35B-A3B natively ships a **trained 41st layer (`blk.40` / `mtp.layers.0`)** for Multi-Token Prediction (MTP) that v1 skipped.

**`.q4sm120 v2`** solves both in one stroke by replacing scalar 2-bit `HQ2_G32 (2.500 bpw)` with an **8-dimensional `2 KB SMEM E8P_G64` spherical lattice (`2.125 bpw`)**:
1. **`+0.762 to +0.797 dB` higher SQNR** (`9.68 -> 10.47 dB`, Cosine `0.945 -> 0.954`) on real Qwen4-35B-A3B routed experts — **at `-15.0%` fewer bits per weight!**
2. **`-1.406 GiB` saved across 40 layers** (vs pure `HQ2_G32`), funding BOTH the **real trained `blk.40` MTP head (`233.5 MiB`)** AND upgrading **`+12` to `+21` MORE middle-layer expert matrices from 2-bit to 3.5-bit `HQ3_G32` (`15.32 dB`)** inside the exact same `<= 12.8 GiB` RTX 5060 Ti budget!
3. **`35.97 µs` Cold-L2 (`96 MiB`) 8-Expert MoE Decode** (`1.342×` faster than same-pipeline `HQ2_G32` `48.26 µs`, matching Wave-1 `P3` `lop3.b32` `HQ2_G32` `35.9 µs` while carrying 15% less DRAM traffic!). *(Erratum — Clean-room MIT codebook replacement: `scripts/gen_e8p_codebook.py`, SHA-256 `e5eeb02907db1c7aa13dd19efb0e391cb3c7bff59ccfa744a05611cbc998a1bf`, re-measured at `+0.763 / +0.781 / +0.798 dB` SQNR and `34.53–35.42 µs` (`1.362×–1.398×`) Cold-L2 8-expert decode; see `VERIFICATION_REPORT.md §14`.)*

---

## 2. `E8P_G64` (`Q4SM120_DTYPE_E8P_G64 = 7u`, `2.125 bpw`) Binary & Silicon Contract

### 2.1 Binary Layout (100% 128-Bit Coalesced, 4 KiB Expert Aligned)
- **Codebook (`E8P_V2_CODEBOOK[256][8]`)**:
  - **256** unsigned 8-D sign-symmetric VQ prototypes initialized from odd-integer vectors ($\{1,3,5,7\}^8$, $\ell_2^2 \le 48$) and Lloyd-Max refined on $|\mathcal{N}(0, I_8)|$, quantized strictly to `uint8_t ∈ [12, 127]` (**`256/256` active clusters, zero zeros!**).
  - Exact size: **`256 × 8 bytes = 2,048 bytes` (`2.0 KB` exact)**, stored as `uint2[256]`. *(Clean-room MIT codebook SHA-256: `e5eeb02907db1c7aa13dd19efb0e391cb3c7bff59ccfa744a05611cbc998a1bf`, reproducible via `python3 scripts/gen_e8p_codebook.py --verify`; supersedes the initial prototype SHA `615ceb03172aa93ad601285d2b62203060339965e4c54ea5986c03a1d325fd4d`.)*
- **Payload (`data` + `scales` + `tensor_scale`)**:
  - `data` (`[N, K/8]` `uint16_t`, **`2.000 bpw`**): Each 8 consecutive `WHT-64`-rotated weights `(w0..w7)` pack into one `uint16_t`:
    - Low byte (`code & 0xFF`): `abs_idx ∈ [0..255]`
    - High byte (`code >> 8`): 8 independent sign bits (`bit j = 1` negates coordinate `j`)
  - `scales` (`[N, K/64]` `uint8_t`, **`0.125 bpw`**): 1 positive `UE4M3` (`float8_e4m3fn`, max `448.0`, never `0x7F` NaN) byte per **64 weights = 1 exact `WHT-64` block!**
  - `tensor_scale` (`float`): global FP32 multiplier (`max_block_scale / 448.0`).
  - **Exact Dequantization**:
    $$q_j = (-1)^{(\text{code} \gg (8+j)) \& 1} \cdot \text{CB}[\text{code} \& \text{0xFF}][j] \in [-127, -10] \cup [10, 127]$$
    $$w_j = \left(\frac{q_j}{127.0}\right) \cdot \text{e4m3fn}(\text{scale}) \cdot \text{tensor\_scale}$$
- **Exact Coalescing & Expert Strides (`[E, N, K]`)**:
  - `K = 2048` (`gate`/`up`, `N = 512`): `data` = `512 B/row` (`32 × LDG.E.128`), `scales` = `32 B/row` (`2 × LDG.E.128`). Per-expert strides: **`256 KiB` (`data`) + `16 KiB` (`scales`) = `272 KiB/expert`** (`68.00 MiB` per 256-expert matrix, exact 4 KiB multiple, zero padding!).
  - `K = 512` (`down`, `N = 2048`): `data` = `128 B/row` (`8 × LDG.E.128`), `scales` = `8 B/row`. Per-expert strides: **`256 KiB` (`data`) + `16 KiB` (`scales`) = `272 KiB/expert`** (`68.00 MiB` per 256-expert matrix!).

### 2.2 Blackwell `sm_120a` Zero-Constant-Cache & Carry-Free `__dp4a` Architecture
1. **Zero `__constant__` Serialization**: Codebook lives in read-only global `__device__ const uint2 kE8pV2CodebookDev[256]` (`2,048 B gmem`) and is cooperatively loaded once per CTA into **`__shared__ uint2 smem_cb[256]` (`2,048 B`)** — completely immune to constant-cache `LDC` warp serialization.
2. **Zero-SMEM 3-ALU Carry-Free Sign Flip**: Because every codebook magnitude lies strictly in `[10, 127]` (never `0`), two's-complement negation of any subset of 4 signed `int8` lanes in a `uint32_t` word NEVER carries across byte boundaries! Expanding 4 sign bits `s4 ∈ [0..15]` into a 4-byte mask takes **zero SMEM reads** and **3 ALU ops**:
   ```cpp
   uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;
   uint32_t m4   = (ones << 8) - ones;
   uint32_t w4   = (mag4 ^ m4) + ones;   // Exact signed int8x4 -> straight into __dp4a!
   ```
3. **1 Lane = 1 `WHT-64` Block (`64` Weights = `1 × uint4` `LDG.E.128`)**:
   - Inline warp-shuffle `WHT-64` (`0.125f` exact scale) + per-64 symmetric `int8` `X` quant into SMEM (`2 KB` for `K=2048`) -> `ld.global.nc.L1::no_allocate.L2::256B.v4.u32` streaming load -> `LDS.64` from `2 KB smem_cb` -> 16× `IDP.4A.S8.S8` (`__dp4a`) -> 1× native `cvt.rn.f16x2.e4m3x2` scale FMA.
   - `Gate+Up+SiLU` amortizes the `2 KB` SMEM load & `WHT-64` across **32 rows/CTA** (`128` CTAs, `4,224 B` SMEM, `0` spills); `Down+Reduce` runs **64 CTAs** (`6,464 B` SMEM, `0` spills, zero `atomicAdd`).

---

## 3. Verified RTX 5060 Ti Results (`HQ2_G32` vs `E8P_G64`)

### 3.1 Real Qwen4-35B-A3B (`blk.40` `Q4_K` Routed Experts) SQNR & Cosine Gain
Measured via `scripts/pack_q4sm120_v2_proto.py` on 8 real `Q4_K` (`4.5 bpw`) Qwen4-35B-A3B routed experts (with `WHT-64`):

| Projection | `HQ2_G32` (`2.500 bpw`) SQNR | `HQ2_G32` Cos | **`E8P_G64` (`2.125 bpw`) SQNR** | **ΔSQNR** | **`E8P_G64` Cos** | `E8P_G64` MaxAbs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gate_proj` `[8, 512, 2048]` | `9.709 dB` | `0.945031` | **`10.471 dB`** | **`+0.762 dB`** | **`0.954086`** | `0.13902` |
| `up_proj` `[8, 512, 2048]` | `9.687 dB` | `0.944755` | **`10.468 dB`** | **`+0.780 dB`** | **`0.954049`** | `0.10764` |
| `down_proj` `[8, 2048, 512]` | `9.667 dB` | `0.944492` | **`10.464 dB`** | **`+0.797 dB`** | **`0.954013`** | `0.09640` |

### 3.2 Compiler Audit & CUDA Verification (`bench/bench_q4sm120_e8p_v2`)
- **Spills & Linkage**: **`11/11` kernels = `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`dequant`: `40` regs / `2,048 B` SMEM; `gemv`: `33–36` regs; `moe_gate_up`: `59` regs / `4,224 B` SMEM; `moe_down`: `50` regs / `6,464 B` SMEM; `mma_bf16`: `71` regs); `ldd` & `nm -u` = **`libcudart` ONLY**; `oom_kill = 0`.
- **Gate 1 (Python ↔ CUDA Bit-Exact Dequant on Real Qwen4 `gate[0]`)**: `vs Python max_abs = 1.49e-08, cos = 1.0000000` | `vs CPU FP64 max_abs = 1.33e-08` (**PASS**).
- **Gate 2 (Single-Matrix WHT-64 Decode GEMV)**: `[512×2048] cos = 0.999942`, `[2048×512] cos = 0.999940` (**PASS**).
- **Gate 3A (Fused 2-Launch 8-Expert MoE Decode vs CPU FP64)**: `cos = 0.999914, max_abs = 0.00647` (**PASS**).
- **Gate 3B (Cold-L2 `96 MiB` Flush ABBA CUDA Graph 8-Expert MoE Decode, 41 trials)**:

| Format | Bits/Weight | 8-Exp DRAM Read | Cold-L2 Median | Effective BW | Speedup vs Same-Pipeline `HQ2_G32` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `HQ2_G32` (v1 ref) | `2.500 bpw` | `7.500 MiB` | `48.26 µs` | `163.0 GB/s` | `1.000×` |
| **`E8P_G64` (v2 `2 KB SMEM`)** | **`2.125 bpw`** | **`6.375 MiB` (`-15%`)** | **`35.97 µs`** *(clean-room: `34.53–35.42 µs`)* | **`185.9 GB/s`** *(`188.7–193.6 GB/s`)* | **`1.342×`** *(clean-room: **`1.362×–1.398×`**)* |

- **Gate 4 (Zero-cuBLAS `mma.sync.m16n8k16` TC-Prefill, Real Weights, `0xFF` Poison)**:
  - `M = 17` (odd): `cos = 0.999997`, Cold-L2 `113.66 µs` (**PASS**)
  - `M = 64`: `cos = 0.999997`, Cold-L2 `119.84 µs` (**PASS**)
  - `M = 512`: `cos = 0.999997`, Cold-L2 `144.54 µs` (`7.43 TF`, single-expert) (**PASS**)

### 3.3 Exact 40-Layer + Real `blk.40` MTP VRAM Reallocation Math (`<= 12.8 GiB` Cap)

| Configuration | Routed Policy (120 Matrices + MTP) | GPU StaticArena | Free VRAM (16 GB) | Notes |
| :--- | :--- | ---: | ---: | :--- |
| v1 Pure `HQ2_G32` (40L, no MTP) | `120 HQ2` | `10.631 GiB` | `5.30 GiB` | Baseline 2.50 bpw |
| **v2 Pure `E8P_G64` (40L, no MTP)** | **`120 E8P`** | **`9.225 GiB`** | **`6.70 GiB`** | **`-1.406 GiB` saved + `+0.78 dB` SQNR!** |
| v1 Mixed (40L, no MTP) | `56 HQ3 + 64 HQ2` | `12.381 GiB` | `3.55 GiB` | Current production v1 pack |
| **v2-A (v1 -> E8P + Real `blk.40`)** | `56 HQ3 + 64 E8P + blk.40 (233.5 MiB)` | **`11.859 GiB`** | **`4.07 GiB`** | **`-535 MiB` smaller WITH real MTP!** |
| **v2-B (Budget-Matched Recommended)** | **`68 HQ3 + 52 E8P + blk.40`** | **`12.375 GiB`** | **`3.55 GiB`** | **+12 MORE `HQ3` mats + real MTP!** |
| **v2-C (Max Quality `<= 12.8 GiB`)** | **`77 HQ3 (64%!) + 43 E8P + blk.40`** | **`12.761 GiB`** | **`3.17 GiB`** | **+21 MORE `HQ3` mats + real MTP!** |

---

## 4. Official `blk.40` Real Trained Qwen4 MTP Head Contract

Audited directly from read-only `Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf` (`blk.40.*`), `Qwen4-35B-A3B-FP8` `model.safetensors.index.json` (`mtp.*`, `1,565` keys = `29` non-expert + `1,536` expert tensors across shards `00031..00033`), and `qwen4_config.json` (`mtp: {"hybrid": true, "layer_types": ["full_attention"], "num_hidden_layers": 1, "rope_theta": 10000000}`, `mtp_use_dedicated_embeddings: false`).

### 4.1 Exact 4-Stream HC Forward-Pass Math (`t -> t+1` Draft Prediction)
Given the main 40-layer model's final 4-stream HC residual $H^{(40)}_t \in \mathbb{R}^{4 \times 2048}$ (`[8192]`) and the sampled/verified next token's embedding $e_{t+1} = \text{embed\_tokens}[\text{tok}_{t+1}] \in \mathbb{R}^{2048}$:

1. **Pre-FC Normalization**:
   - $\hat{e} = \text{RMSNorm}(e_{t+1},\; \text{MTP.enorm},\; \varepsilon=10^{-6}) \in \mathbb{R}^{2048}$
   - $\hat{h} = \text{RMSNorm}(H^{(40)}_t,\; \text{MTP.hnorm},\; \varepsilon=10^{-6}) \in \mathbb{R}^{4 \times 2048}$ (normalized per stream or over `[8192]` matching HC norm)
2. **Per-Stream Embedding + Hidden Fusion (`MTP.eh_proj` `[2048, 4096]`)**:
   - Official HF splits `eh_proj` into `mtp.fc_embedding.weight` (`[2048, 2048]`) + `mtp.fc_hidden.weight` (`[2048, 2048]`), concatenated along `K = 4096` into GGUF `blk.40.nextn.eh_proj.weight` (`[2048, 4096]`).
   - For each HC stream $s \in \{0, 1, 2, 3\}$:
     $$R^{(0)}_s = W_{\text{fc\_emb}}\,\hat{e} + W_{\text{fc\_hid}}\,\hat{h}_s = W_{\text{eh\_proj}} \begin{bmatrix}\hat{e} \\ \hat{h}_s\end{bmatrix} \in \mathbb{R}^{2048}$$
   - Note: $W_{\text{fc\_emb}}\,\hat{e}$ is computed **once** and added to all 4 streams!
3. **1 Full QSA + 256-Expert MoE Block (`MTP.qsa.*`, `MTP.hc_*`, `MTP.moe.*`)**:
   - Structurally **100% identical** to a QSA layer (`L03, L07, ..., L39`):
     - `hc_attn` (`[8192] -> [260, 8192] -> [8192, 256]`) + **QSA Full Attention** (`Hq=16, Hkv=2, D=256, RoPE θ=1e7, partial_rotary=0.25`, with `q_proj [8192,2048]` gated, `k/v_proj [512,2048]`, `o_proj [2048,4096]`, `q/k_norm [256]`, and sparse indexer `q/k_proj` + `q/k_norm`), keeping its own 1-layer KV cache (`+1` KV bank = `~2 MiB` @ `2048` ctx).
     - `hc_ffn` + **256-Expert MoE** (`top_k=8`, `Im=512`, `shared_expert` + `256` routed experts).
4. **Output HC Mixer (`MTP.output_hc.*`) -> Shared `lm_head.weight`**:
   - Reduces 4-stream HC output $R^{(1)} \in \mathbb{R}^{4 \times 2048}$ via `MTP.output_hc.{norm,down,up}` to $y_{\text{mtp}} \in \mathbb{R}^{2048}$, then multiplies by the **shared `lm_head.weight` (`[248320, 2048]`, `0 B` extra VRAM!)** to produce draft logits for token `t+2`!
   - **Cascade with Opt-4 (`cpu_suffix_drafter.hpp`)**: Run CPU SAM first (`0.3 µs`); invoke `blk.40` MTP ONLY on SAM misses (or to extend `K=1 -> K=2`), feeding directly into `q4sm120_mtp`'s verified `T=3` speculative verifier (`241–354 tok/s`)!

### 4.2 Complete `blk.40` Tensor Directory & `.q4sm120 v2` VRAM Budget (`layer_id = 40`)

| `.q4sm120 v2` Canonical Name | Official FP8 HF Key (`mtp.*`) | GGUF Key (`blk.40.*`) | Shape | v2 Dtype | Exact Size |
| :--- | :--- | :--- | :--- | :--- | ---: |
| `L40.mtp.enorm` | `mtp.pre_fc_norm_embedding.weight` | `blk.40.nextn.enorm.weight` | `[2048]` | `F32` | `8 KiB` |
| `L40.mtp.hnorm` | `mtp.pre_fc_norm_hidden.weight` | `blk.40.nextn.hnorm.weight` | `[8192]` | `F32` | `32 KiB` |
| `L40.mtp.eh_proj` | concat(`fc_embedding`, `fc_hidden`) | `blk.40.nextn.eh_proj.weight` | `[2048, 4096]` | `NVFP4` | `4.50 MiB` |
| `L40.mtp.output_hc.norm` | `mtp.hyper_connection_mixer.hc_norm.weight` | `blk.40.nextn.hc_head_norm.weight` | `[8192]` | `F32` | `32 KiB` |
| `L40.mtp.output_hc.down` | `mtp.hyper_connection_mixer.input_mix_weight_down.weight` | `blk.40.nextn.hc_head_down.weight` | `[256, 8192]` | `NVFP4` | `1.13 MiB` |
| `L40.mtp.output_hc.up` | `mtp.hyper_connection_mixer.input_mix_weight_up.weight` | `blk.40.nextn.hc_head_up.weight` | `[8192, 256]` | `NVFP4` | `1.13 MiB` |
| `L40.hc_{attn,ffn}.norm` | `mtp.layers.0.{attn,mlp}_hyper_connection.hc_norm.weight` | `blk.40.hc_{attn,ffn}_norm.weight` | `2 × [8192]` | `F32` | `64 KiB` |
| `L40.hc_{attn,ffn}.down_inject` | concat(`input_mix_weight_down`, `block_inject_weight`) | `blk.40.hc_{attn,ffn}_down_inject.weight` | `2 × [260, 8192]` | `NVFP4` | `2.29 MiB` |
| `L40.hc_{attn,ffn}.up` | `mtp.layers.0.{attn,mlp}_hyper_connection.input_mix_weight_up.weight` | `blk.40.hc_{attn,ffn}_up.weight` | `2 × [8192, 256]` | `NVFP4` | `2.25 MiB` |
| `L40.qsa.q_proj` | `mtp.layers.0.self_attn.q_proj.weight` | `blk.40.attn_q.weight` | `[8192, 2048]` | `NVFP4` | `9.00 MiB` |
| `L40.qsa.{k,v}_proj` | `mtp.layers.0.self_attn.{k,v}_proj.weight` | `blk.40.attn_{k,v}.weight` | `2 × [512, 2048]` | `NVFP4` | `1.13 MiB` |
| `L40.qsa.o_proj` | `mtp.layers.0.self_attn.o_proj.weight` | `blk.40.attn_output.weight` | `[2048, 4096]` | `NVFP4` | `4.50 MiB` |
| `L40.qsa.{q,k}_norm` | `mtp.layers.0.self_attn.{q,k}_norm.weight` | `blk.40.attn_{q,k}_norm.weight` | `2 × [256]` | `F32` | `2 KiB` |
| `L40.qsa.indexer_q_proj` | `mtp.layers.0.self_attn.indexer.index_qk_proj[:512]` | `blk.40.indexer.q_proj.weight` | `[512, 2048]` | `NVFP4` | `0.56 MiB` |
| `L40.qsa.indexer_k_proj` | `mtp.layers.0.self_attn.indexer.index_qk_proj[512:]` | `blk.40.indexer.k_proj.weight` | `[128, 2048]` | `BF16` | `0.50 MiB` |
| `L40.qsa.indexer_{q,k}_norm` | `mtp.layers.0.self_attn.indexer.{q,k}_layernorm.weight` | `blk.40.indexer.{q,k}_norm.weight` | `2 × [128]` | `F32` | `1 KiB` |
| `L40.moe.router` | `mtp.layers.0.mlp.gate.weight` | `blk.40.ffn_gate_inp.weight` | `[256, 2048]` | `BF16` | `1.00 MiB` |
| `L40.moe.shared_gate_inp` | `mtp.layers.0.mlp.shared_expert_gate.weight` | `blk.40.ffn_gate_inp_shexp.weight` | `[2048]` | `F32` | `8 KiB` |
| `L40.moe.shared.{gate,up,down}` | `mtp.layers.0.mlp.shared_expert.{gate,up,down}_proj.weight` | `blk.40.ffn_{gate,up,down}_shexp.weight` | `3 × 1.05M` | `NVFP4` | `1.69 MiB` |
| `L40.moe.routed.{gate,up,down}` | `mtp.layers.0.mlp.experts.{0..255}.{gate,up,down}_proj` | `blk.40.ffn_{gate,up,down}_exps.weight` | `3 × 268.4M` | **`E8P_G64`** | **`204.00 MiB`** |
| **Total `blk.40` MTP Head** | **30 Canonical Tensors (`layer_id = 40`)** | **100% in shards `00031..00033`** | **`857.7M` params** | **`NVFP4` + `E8P_G64`** | **`233.5 MiB`** |

*(Optional high-precision variant: `L40.moe.routed.down` in `HQ3_G32` adds `+44 MiB` -> `277.5 MiB` total `blk.40` VRAM.)*

---

## 5. Reproducible Build & Verification Commands

```bash
source $QWEN4_BENCH_DIR/env.sh && cd $QWEN4_ROOT
flock /tmp/gpu_5060ti.lock -c '
  set -euo pipefail
  $QWEN4_BENCH_DIR/venvs/ops/bin/python -u scripts/pack_q4sm120_v2_proto.py --export-fixture /tmp/e8p_v2_real_fixture.bin
  nvcc -O3 -std=c++17 -arch=sm_120a -ccbin /usr/bin/g++-14 -Xptxas -v -Iinclude -Ikernels -c kernels/q4sm120_e8p_v2.cu -o build/q4sm120_e8p_v2.o
  nvcc -O3 -std=c++17 -arch=sm_120a -ccbin /usr/bin/g++-14 -Xptxas -v -Iinclude -Ikernels bench/bench_q4sm120_e8p_v2.cu build/q4sm120_e8p_v2.o -o build/bench_q4sm120_e8p_v2
  ./build/bench_q4sm120_e8p_v2 --fixture /tmp/e8p_v2_real_fixture.bin
'
```
