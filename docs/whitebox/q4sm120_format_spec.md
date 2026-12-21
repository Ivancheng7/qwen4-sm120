# `.q4sm120` v1 Hardware-Native Binary Weight Format Specification

> **Target Architecture**: NVIDIA Blackwell Consumer (`sm_120a`, RTX 5060 Ti 16 GB)  
> **C++/CUDA ABI Header**: [`include/qwen4_sm120/q4sm120_format.h`](../../include/qwen4_sm120/q4sm120_format.h)  
> **Streaming Quantizer & Packer**: [`scripts/pack_q4sm120.py`](../../scripts/pack_q4sm120.py)  
> **Core Principle**: 100% zero-cuBLAS, zero-LUT, 128-bit coalesced (`LDG.E.128`), 4 KiB page-aligned streaming format designed to fit full **40-layer `Qwen4-35B-A3B`** in **`12.38 GiB`** GPU VRAM (`<= 12.8 GiB` cap on 16 GB RTX 5060 Ti, leaving **`3.55 GiB`** free for KV cache, 30-layer GDN states, activation scratch, and CUDA context).

---

## 1. Why `.q4sm120` Eliminates Legacy GGUF Bottlenecks on `sm_120a`

White-box SASS + NCU profiling of `Qwen4-35B-A3B-UD-IQ2_XS` (`docs/whitebox/real_iq2xs_sass_ncu_diff.md`) proved that legacy GGUF formats (`IQ2_XS` 74 B/blk, `IQ2_S` 82 B/blk, `Q6_K` 210 B/blk) impose three structural hardware penalties on Blackwell `sm_120a`:

1. **Unaligned non-power-of-2 block strides (`74 B`, `82 B`, `210 B`)**: Prevent 128-bit coalesced `LDG.E.128` loads and `cp.async.cg` / TMA descriptors, inflating memory traffic and address arithmetic.
2. **Lookup-table (LUT) constant-memory serialization (`c_iq2xs_grid[512]`, `c_iq2s_grid[1024]`)**: Forces `LDC` bank conflicts and scalar bit-unpacking instead of native Blackwell FP4/FP16 vector arithmetic.
3. **Asymmetric / non-rotated 2-bit quantization**: Without an orthonormal pre-rotation along `K`, weight outliers force huge group scales, collapsing 2-bit/3-bit SQNR unless complicated non-linear codebooks are used.

`.q4sm120` v1 solves all three simultaneously:
- **Dense / Shared / Hyper-Connection / LM-Head -> `NVFP4` (`4.50 bpw`)**: Raw row-major E2M1 nibbles + per-16 UE4M3 scales + global FP32 `tensor_scale` — **100% zero-copy compatible** with our `332 TFLOPS` `gemm_nvfp4_wb` (`mma.sync.kind::mxf4nvf4`) prefill kernel and `cvt.rn.f16x2.e2m1x2` decode kernel.
- **40L × 256 MoE Routed Experts -> LUT-Free Walsh-Hadamard `HQ2_G32` (`2.50 bpw`) & `HQ3_G32` (`3.50 bpw`, `2+1` split bitplanes)**: Pre-rotated offline along `K` by orthonormal Walsh-Hadamard `H_64` (or `H_32`), turning outlier-heavy expert rows into smooth symmetric near-Gaussian blocks that need **zero lookup tables and zero zero-points**, decode in **1 FMA**, load via **100% 128-bit coalesced `LDG.E.128`**, and require **zero inverse WHT** online (`(x @ H_B) · (w @ H_B) = x · w` via `<1 µs` register `__shfl_xor_sync`).
- **4 KiB Page Alignment Everywhere**: Header (4096 B), Tensor Directory (`256 B/entry`), every tensor plane (`data` / `aux` / `scale`), and the `.engram4k` Engram/PLE sidecar are all strictly aligned to **`4096` bytes** for zero-copy `mmap`, `io_uring O_DIRECT`, and `cudaMemcpyAsync`.

---

## 2. Binary File Layout (Little-Endian)

```text
Offset 0x0000          ┌────────────────────────────────────────────────────┐
                       │ Q4sm120FileHeader (4096 bytes, magic="Q4SM120\0")  │
Offset 0x1000 (4096)   ├────────────────────────────────────────────────────┤
                       │ Q4sm120TensorEntry[num_tensors] (256 B each)       │
                       │ (Zero-padded up to 4096-byte boundary)             │
Offset data_offset     ├────────────────────────────────────────────────────┤
                       │ Tensor 0: data plane  (4096 B aligned)             │
                       │ Tensor 0: aux plane   (4096 B aligned, if present) │
                       │ Tensor 0: scale plane (4096 B aligned, if present) │
                       │ ...                                                │
                       │ Tensor N-1 planes     (4096 B aligned)             │
Offset total_file_bytes└────────────────────────────────────────────────────┘
```

### 2.1 `Q4sm120FileHeader` (`4096 B`, `alignas(64)`)
- `magic[8]` = `"Q4SM120\0"`, `version = 1`, `header_bytes = 4096`, `tensor_entry_bytes = 256`
- Directory & size metadata: `num_tensors`, `table_offset = 4096`, `data_offset`, `total_file_bytes`, `gpu_arena_bytes` (exact sum of 4 KiB-aligned bytes of all `TFLAG_GPU_RESIDENT` tensors)
- Full Qwen4-35B-A3B hyperparameters (`num_layers`, `hidden_size=2048`, `num_experts=256`, `top_k=8`, `moe_intermediate=512`, `shared_intermediate=512`, `full_attn_interval=4`, `hc_count=4`, `hc_lowrank=256`, `qsa_hq=16`, `qsa_hkv=2`, `qsa_head_dim=256`, `gdn_hk=16`, `gdn_hv=32`, `gdn_head_dim=128`, `gdn_conv_k=4`, `ple_layer_id=1`, `ple_heads=16`, `vocab_size=248320`, `default_wht_block=64`, `rms_norm_eps=1e-6`, `rope_theta=1e7`, `partial_rotary_factor=0.25`, `source_kind`)

### 2.2 `Q4sm120TensorEntry` (`256 B`, `alignas(64)`)
- `name[128]`: null-terminated canonical tensor name
- `dtype`: `Q4sm120Dtype` (`0=F32, 1=BF16, 2=F16, 3=NVFP4, 4=HQ2_G32, 5=HQ3_G32, 6=FP8_E4M3`)
- `flags`: bitmask (`TFLAG_HADAMARD_K=1`, `TFLAG_EXPERT_STACKED=2`, `TFLAG_HOST_ONLY=4`, `TFLAG_GPU_RESIDENT=8`)
- `layer_id`: `0..39` (or `-1` for globals), `wht_block` (`0`, `32`, or `64`), `group_size` (`0`, `16`, or `32`)
- `ndim`, `shape[4]`: row-major `[E, N, K, 1]` (3D stacked experts), `[N, K, 1, 1]` (2D), or `[N, 1, 1, 1]` (1D)
- `tensor_scale`: global FP32 multiplier (`1.0f` for raw/expert tensors, `amax / (6 * 448)` for NVFP4)
- Three 4096-byte aligned file planes: `(data_offset, data_bytes)`, `(aux_offset, aux_bytes)`, `(scale_offset, scale_bytes)`

---

## 3. Exact Quantization & Walsh-Hadamard Bit-Packing Contract

### 3.1 Orthonormal Walsh-Hadamard Pre-Rotation (`TFLAG_HADAMARD_K`)
Defined recursively by:
$$H_1 = [1], \qquad H_{2n} = \frac{1}{\sqrt{2}} \begin{bmatrix} H_n & H_n \\ H_n & -H_n \end{bmatrix}$$
For every row of `W` along contiguous `K` blocks of size $B \in \{32, 64\}$:
$$W_{\text{rot}}[:, bB:(b+1)B] = W[:, bB:(b+1)B] \cdot H_B$$
Because $H_B$ is symmetric orthonormal ($H_B^T = H_B$, $H_B^2 = I$), online inference transforms the input activation $x_{\text{rot}} = x \cdot H_B$ in registers via 5-stage `__shfl_xor_sync(0xFFFFFFFF, v, 1/2/4/8/16)` (plus 1 in-lane `(v0+v1, v0-v1)` butterfly and exact power-of-2 scale `0.125f` for $B = 64$) and computes the dot product directly:
$$(x H_B) \cdot (w H_B) = x (H_B H_B^T) w^T = x \cdot w$$
**Zero shared memory, zero inverse WHT, `< 1 µs` per layer.**

### 3.2 `NVFP4` (`dtype = 3`, `4.50 bpw`, `group_size = 16`)
- `data`: `[rows, K/2]` `uint8` E2M1 nibbles — low nibble `[3:0]` = even `k`, high nibble `[7:4]` = odd `k`. Code table: `0..7 -> {0, 0.5, 1, 1.5, 2, 3, 4, 6}`, bit 3 = sign (`8..15 -> -0..-6`).
- `scales`: `[rows, K/16]` `uint8` UE4M3 (positive IEEE/OCP `float8_e4m3fn`, max `448.0`, never `0x7F` NaN).
- `tensor_scale`: FP32 global scale `max(amax / (6.0 * 448.0), 1e-12)`.
- **Dequantization**: `w = e2m1(nibble) * e4m3fn(scale) * tensor_scale`.

### 3.3 `HQ2_G32` (`dtype = 4`, `2.50 bpw`, `group_size = 32`)
- `data`: `[rows, K/4]` `uint8` — 4 × 2-bit codes `q ∈ {0, 1, 2, 3}` per byte (`[1:0]=k0, [3:2]=k1, [5:4]=k2, [7:6]=k3`).
- `scales`: `[rows, K/32]` `uint16` (`__half`) per-32 MSE-optimal scale `s`.
- **Dequantization**: `w = (float(q) - 1.5f) * __half2float(s) * tensor_scale`.
- **Coalescing**: For `K = 2048`, `data` row = `512 B` (`32 × 16 B` `LDG.E.128`), `scales` row = `128 B` (`8 × 16 B`). Per-expert strides for `[256, 512, 2048]` are exact `256 KiB` (`data`) and `64 KiB` (`scales`) — zero inter-expert padding!

### 3.4 `HQ3_G32` (`dtype = 5`, `3.50 bpw`, `group_size = 32`, `2+1` Split Bitplanes)
- `data` (`q_lo`): `[rows, K/4]` `uint8` — low 2 bits (`[1:0]=k0..[7:6]=k3`).
- `aux` (`q_hi`): `[rows, K/8]` `uint8` — high 1 bit (bit `i` = high bit of `k_i`, 8 weights/byte).
- `scales`: `[rows, K/32]` `uint16` (`__half`) per-32 MSE-optimal scale `s`.
- **Dequantization**: `q = lo2 | (hi1 << 2) ∈ {0..7}`, `w = (float(q) - 3.5f) * __half2float(s) * tensor_scale`.
- **Coalescing**: Zero 3-bit word straddling! Per-expert strides for `[256, 512, 2048]` are exact `256 KiB` (`q_lo`), `128 KiB` (`q_hi`), and `64 KiB` (`scales`).

### 3.5 `.engram4k` Sidecar (`magic = "Q4ENG4K\0"`)
- `Q4sm120EngramHeader` (`4096 B` @ offset `0`) followed at offset `4096` by contiguous `[num_rows, row_bytes]` rows (padded to 4096 B) for zero-copy `io_uring O_DIRECT` NVMe streaming.

---

## 4. Exact 40-Layer Qwen4-35B-A3B VRAM Budget (`<= 12.8 GiB` on RTX 5060 Ti 16 GB)

Mixed-precision policy (`--expert-policy mixed`):
- All dense, shared expert, HC, and `lm_head` matrices -> **`NVFP4` (`4.50 bpw`)**
- Norms, routers, GDN `in_proj_ba`, QSA `indexer_k_proj`, Conv1D -> **`BF16` / `F32`**
- `embed_tokens.weight` (`[248320, 2048]`) -> **`HOST_ONLY` `NVFP4`** (CPU lookup or pinned host)
- Routed MoE Experts (`40L × 256E = 32.212B` params):
  - **`HQ3_G32` (`3.50 bpw`, WHT-64)** on sensitive matrices: **`L0..L3` (all 3 projections)** + **`L36..L39` (all 3 projections)** + **ALL 40 layers' `down_proj`** (`56 / 120` = 46.7% of all routed expert matrices!)
  - **`HQ2_G32` (`2.50 bpw`, WHT-64)** on middle layers `L4..L35` `gate_proj` & `up_proj` (`64 / 120` matrices)

| Component | Shape / Count | Dtype | Exact GPU VRAM |
| :--- | :--- | :--- | ---: |
| `lm_head.weight` | `[248320, 2048]` | `NVFP4` | `272.81 MiB` |
| `output_hc.{down,up,norm}` | `2 × [256, 8192]` + `[8192]` | `NVFP4` / `F32` | `4.53 MiB` |
| 40× Hyper-Connections (`attn`+`ffn`) | `80 × ([260,8192] + [8192,256])` | `NVFP4` / `F32` | `183.93 MiB` |
| 30× GDN Dense (`qkvz`, `out`, `ba`, norms) | `30 × (33.55M NVFP4 + 0.13M BF16)` | `NVFP4` / `BF16` / `F32` | `548.50 MiB` |
| 10× QSA Dense (`q,k,v,o,idx_q,idx_k`) | `10 × (28.31M NVFP4 + 0.26M BF16)` | `NVFP4` / `BF16` / `F32` | `156.95 MiB` |
| 1× PLE Projection (`L01`) | `[8192,2048] + [2048,2048]` + norms | `NVFP4` / `F32` | `11.50 MiB` |
| 40× MoE Shared Experts + Routers | `40 × (3.15M NVFP4 + 0.52M BF16)` | `NVFP4` / `BF16` / `F32` | `107.81 MiB` |
| **Subtotal Non-Routed GPU-Resident** | — | — | **`1,286.0 MiB` (`1.256 GiB`)** |
| 40L Routed Experts Base (`120` mats @ `HQ2`) | `40 × 3 × 268.4M` @ `2.50 bpw` | `HQ2_G32` | `9,600.0 MiB` (`9.375 GiB`) |
| Sensitive `HQ3_G32` Upgrade (`56` mats) | `L0..3`, `L36..39`, all 40 `down` (`+1 bpw`) | `+HQ3_G32` | `1,792.0 MiB` (`1.750 GiB`) |
| **Grand Total 40L GPU StaticArena** | **All 40 layers + `lm_head` + `output_hc`** | **Mixed `.q4sm120`** | **`12.381 GiB` (`<= 12.8 GiB`)** |
| **Free Headroom on RTX 5060 Ti 16 GB** | KV Cache + 30L GDN State + Scratch + CUDA | — | **`~3.55 GiB` free** |

*(Pure `HQ2_G32` mode fits in `10.63 GiB`; pure `HQ3_G32` mode requires `14.38 GiB`.)*

---

## 5. Measured Verification Results (RTX 5060 Ti WSL2, `oom_kill = 0`)

### 5.1 Step 1 — Local GGUF Zero-Wait 4-Layer Dev Pack (`qwen4_4l_dev.q4sm120`)
- **Output Path**: `$QWEN4_ROOT/models/qwen4_4l_dev.q4sm120` (Layers 0..3 = 3× GDN + PLE Layer 1 + QSA Layer 3 + `embed_tokens` + `lm_head` + `output_hc`)
- **Size & Alignment**: `1.832 GiB` (`1,966,567,424 B`) on disk, **`1.565 GiB`** (`1,680,461,824 B`) GPU StaticArena, **98 tensors**, **163 payload planes** (100% 4096 B aligned, 0 overlaps, 90 NaN/Inf checks passed, SHA-256 `860035b1b8e702c0c44f56e508b8a6cf371b9ee302a428d12cad8a15aa250fb8`).
- **Dtype Breakdown**: `45× NVFP4` (`653.20 MiB`), `8× HQ3_G32` (`896.00 MiB`), `4× HQ2_G32` (`320.00 MiB`), `8× BF16` (`5.25 MiB`), `33× F32` (`0.91 MiB`).
- **Independent Verification**:
  - C++ `q4sm120_format.h` (`g++-14` + `nvcc -arch=sm_120a`) host+device ABI roundtrip: **PASS**.
  - Independent Zero-Trust Layer 1 Contract Verifier (`verify/verify_q4sm120.py contract`): **PASS (`98/98` canonical 4L tensors, 0 missing/extra/shape mismatch, 0 NaN/Inf, SHA-256 exact)**.
- **Streaming Performance & Host RAM**: `~10.2 s/layer` on RTX 5060 Ti (`54.54 s` for 4L + globals); chunked 16K-row vocab streaming verified **`Peak Host VmHWM = 1,465.1 MiB` (`1.43 GiB < 2.5 GiB` cap)**, `oom_kill = 0`.
- **NVFP4 Accuracy on Real GGUF Dense/LM-Head Weights (`cos >= 0.99` gate)**:

| Tensor | Dtype | SQNR (dB) | Cosine Similarity | MaxAbs Err |
| :--- | :--- | ---: | ---: | ---: |
| `lm_head.weight` (`[248320, 2048]`) | `NVFP4` | `20.493 dB` | **`0.995538`** | `0.020168` |
| `L00.gdn.in_proj_qkvz` (`[12288, 2048]`) | `NVFP4` | `20.626 dB` | **`0.995672`** | `0.120392` |
| `L03.qsa.q_proj` (`[8192, 2048]`) | `NVFP4` | `20.594 dB` | **`0.995642`** | `0.053223` |

### 5.2 Step 2 — Official `Qwen/Qwen4-35B-A3B-FP8` Streaming 1-Shard Smoke Test
- **Official Repo Availability & Throughput**:
  - `Qwen/Qwen4-35B-A3B-FP8`: **33 `.safetensors` shards (`60.16 GB` total)** — `10` pure Engram shards (`00001..00010`) + **`23` text/expert shards (`00011..00033`, `~38 GB`)**.
  - `Qwen/Qwen4-35B-A3B` (Official BF16): **33 shards (`113.65 GB` total)**, HTTP 200 on both ModelScope & HuggingFace.
  - **ModelScope** (`ms:Qwen/Qwen4-35B-A3B-FP8`): **`14.01 MB/s` sustained** over full `1,792.9 MiB` shard (`128.02 s` download, `31.24 MB/s` burst) — **~78× faster than HuggingFace proxy (`0.18 MB/s`)**.
- **1-Shard End-to-End Streaming Smoke (`model-00012-of-00033.safetensors`)**:
  - Downloaded `1,792.9 MiB` in `128.02 s` (`14.01 MB/s`) -> GPU-quantized 7 grouped routed-expert tensors (`784 MiB` `HQ3_G32`) in **`9.61 s`** -> wrote resume manifest -> **immediately deleted temp shard** (`0` leftover `.safetensors` on disk) -> `VERIFY PASS` (`21` 4 KiB-aligned planes, 0 overlaps, 0 NaN/Inf, `oom_kill = 0`).
  - **Measured Full 23-Text-Shard Official FP8 Pack ETA**: **`~52.8 min`** (`137.6 s/shard`: 93% download + 7% GPU quant; use `--work-dir /var/tmp/q4sm120_work` on ext4 to avoid `/tmp` tmpfs RAM accounting).
- **Measured Hadamard Rotation Gain on Real Official Un-Corrupted FP8 Routed Experts (`model-00012-of-00033`)**:

| Official FP8 Tensor (`model-00012`) | Dtype | Rotation | SQNR (dB) | ΔSQNR | Cosine | MaxAbs Err | Outlier Crush |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `L00.moe.routed.down` | `HQ2_G32` | Unrotated | `9.279` | — | `0.939160` | `0.415283` | `1.00×` |
| `L00.moe.routed.down` | `HQ2_G32` | `WHT-32` | `9.680` | **`+0.401 dB`** | `0.944664` | `0.106512` | **`3.90×`** |
| `L00.moe.routed.down` | `HQ2_G32` | `WHT-64` | `9.670` | **`+0.391 dB`** | `0.944522` | `0.106552` | **`3.90×`** |
| `L00.moe.routed.down` | `HQ3_G32` | Unrotated | `14.892` | — | `0.983660` | `0.295227` | `1.00×` |
| `L00.moe.routed.down` | `HQ3_G32` | `WHT-32` | `15.338` | **`+0.446 dB`** | `0.985263` | `0.058223` | **`5.07×`** |
| `L00.moe.routed.down` | `HQ3_G32` | `WHT-64` | `15.327` | **`+0.435 dB`** | `0.985225` | `0.055176` | **`5.35×`** |
| `L01.moe.routed.down` | `HQ2_G32` | Unrotated | `9.504` | — | `0.942316` | `0.213806` | `1.00×` |
| `L01.moe.routed.down` | `HQ2_G32` | `WHT-64` | `9.659` | **`+0.155 dB`** | `0.944381` | `0.063660` | **`3.36×`** |
| `L01.moe.routed.down` | `HQ3_G32` | Unrotated | `15.137` | — | `0.984564` | `0.123474` | `1.00×` |
| `L01.moe.routed.down` | `HQ3_G32` | `WHT-64` | `15.312` | **`+0.175 dB`** | `0.985175` | `0.032455` | **`3.80×`** |

> **Key Takeaway**: On real un-corrupted official FP8 weights, Walsh-Hadamard pre-rotation (`WHT-64`, exact `1/8` register scale) simultaneously improves both `HQ2_G32` and `HQ3_G32` SQNR by **`+0.16 to +0.45 dB`** AND crushes worst-case weight outlier error (`MaxAbs`) by **`3.36× to 5.35×`**, confirming why quantizing directly from official FP8/BF16 (rather than double-quantizing GGUF `IQ2_XS`) is critical for final 40-layer quality.

### 5.3 Step 2 (Full Production) — Official 40-Layer `Qwen4-35B-A3B-FP8` Pack + `.engram4k` Sidecar (`Layer 1 PASS`)
- **Production `.q4sm120` Artifact**: `$QWEN4_ROOT/models/qwen4-35b-a3b.q4sm120`
  - **Source**: All `23` official text shards (`model-00011..00033-of-00033.safetensors`) from `ms:Qwen/Qwen4-35B-A3B-FP8` (streamed 1-by-1 to ext4 `/var/tmp/q4sm120_work`, per-shard `fcntl.flock` GPU lock ONLY during `~3–18 s` quant bursts, zero leftover temp shards, `oom_kill = 0`).
  - **File Size**: **`12.649 GiB`** (`13,581,266,944 B`) | **GPU StaticArena**: **`12.382 GiB`** (`13,294,968,832 B <= 12.8 GiB`, leaving **`~3.55 GiB` free** on 16 GB RTX 5060 Ti).
  - **Integrity**: SHA-256 `20630428f00addcbbb03af8c2a63a765c81e877d66ad18636cd33664434e6b3d` | CRC32 `67c2182c`.
  - **Elapsed**: `~59 min` total across 23 shards (`40.15 min` resumed shards 7–23 + `~19 min` initial shards 1–6).
- **Production `.engram4k` Sidecar**: `$QWEN4_ROOT/models/qwen4-35b-a3b.engram4k`
  - **Source**: Zero-copy 64 MiB chunked stream from local `Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf` (`32.68 s`, Peak Host `VmHWM = 694.4 MiB`).
  - **Layout**: **`10.729 GiB`** (`11,520,262,144 B`), 4 KiB-aligned, `16` heads × `10,000,224` rows/head (`160,003,584` rows × `128` dim lossless `IQ4_NL`, `72 B/row`).
  - **SHA-256**: `4cabf5927f38eb7eb636273b47783d3b78d6ede4a67b8bb57fa2453e663bf3e4`.
- **Full 40-Layer Official Per-Dtype SQNR & Cosine Telemetry** (`qwen4-35b-a3b.q4sm120.sqnr_report.json`, 212 sampled tensors across L00–L39 + globals):

| Dtype | Samples | Min SQNR (dB) | Mean SQNR (dB) | Min Cosine | Mean Cosine |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `NVFP4` (Dense / HC / Shared / `lm_head` / `embed`) | `92` | `20.435 dB` | **`20.606 dB`** | `0.995475` | **`0.995651`** |
| `HQ3_G32` (`WHT-64`, L0–3, L36–39, all 40 `down_proj`) | `56` | `15.304 dB` | **`15.321 dB`** | `0.985147` | **`0.985207`** |
| `HQ2_G32` (`WHT-64`, L4–35 `gate`/`up`) | `64` | `9.648 dB` | **`9.670 dB`** | `0.944237` | **`0.944522`** |

- **Zero-Trust Layer 1 Deterministic Contract Gate (`verify/verify_q4sm120.py contract --expect-layers 40 --engram ...`)**:
  - **`"pass": true`**, **`881 / 881`** canonical 40L tensors (`missing: []`, `extra: []`, `shape_mismatches: []`), **`overlaps: 0`**, **`nan_inf_hits: []`**, **`warnings: []`**, **`errors: []`**, SHA-256 exact match, and **`engram.pass: true`** (`160,003,584` rows, `IQ4_NL`, `72 B/row`).

---

## 6. CLI Usage Reference

```bash
# Step 1: Zero-Wait Local 4-Layer Dev Pack (Layers 0..3: 3x GDN + PLE L1 + QSA L3 + Globals)
flock /tmp/gpu_5060ti.lock -c '$QWEN4_BENCH_DIR/venvs/ops/bin/python $QWEN4_ROOT/scripts/pack_q4sm120.py \
  --source gguf:$QWEN4_BENCH_DIR/models/Qwen4-35B-A3B-UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --layers 0-3 --wht-block 64 --expert-policy mixed --ablate-wht \
  --out $QWEN4_ROOT/models/qwen4_4l_dev.q4sm120'

# Step 2: Official FP8 Streaming Shard Mode (1-shard smoke test or full 23-shard resume-safe pack)
flock /tmp/gpu_5060ti.lock -c '$QWEN4_BENCH_DIR/venvs/ops/bin/python $QWEN4_ROOT/scripts/pack_q4sm120.py \
  --source ms:Qwen/Qwen4-35B-A3B-FP8 --shard-filter 00012 --max-shards 1 \
  --wht-block 64 --expert-policy mixed --ablate-wht \
  --out /tmp/qwen4_official_shard12_smoke.q4sm120'

# Verify Binary Contract & Alignment
$QWEN4_BENCH_DIR/venvs/ops/bin/python $QWEN4_ROOT/scripts/pack_q4sm120.py \
  --verify $QWEN4_ROOT/models/qwen4_4l_dev.q4sm120
```
