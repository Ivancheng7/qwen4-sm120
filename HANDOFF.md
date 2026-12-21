# Hardware Ceilings & `Qwen4-35B-A3B` Tensor Contract (`HANDOFF.md`)

Evergreen hardware reference, official `Qwen4-35B-A3B` model contract, and verified RTX 5060 Ti physical ceilings.
For governance rules, repo map, and settled architectural decisions, see [`AGENTS.md`](AGENTS.md), [`ARCHITECTURE.md`](ARCHITECTURE.md), and [`docs/DECISIONS.md`](docs/DECISIONS.md).

---

## 1. Primary Testbed & Toolchain Constraints

- **GPU**: NVIDIA GeForce RTX 5060 Ti 16 GB (`16,310.56 MiB`, consumer Blackwell `sm_120a`, 36 SMs, 32 MiB L2, 128-bit GDDR7 @ 28 Gbps = `448.0 GB/s` theoretical, 180 W TDP).
- **Host**: WSL2 Ubuntu 26.04, Ryzen 5 7500F (12T), **15 GiB Host RAM** (hard OOM cliff: triggering `init.scope` `oom_kill=1` kills WSL2 after 90 s -> cap `nvcc` at `-j2` and run at most 1 GPU job at a time).
- **WDDM Budget**: Windows desktop reserves `~1.5–2.2 GiB` VRAM; exceeding physical VRAM triggers silent WDDM Shared GPU Memory PCIe paging. Keep GPU KV + workspace within safe headroom (`<= 1 GiB` alongside `~14.4 GiB` weights) and flush `>= 3x L2` (`>= 64–96 MiB`) before every timed benchmark launch.
- **ISA Boundary**: Consumer `sm_120` has **no** datacenter `tcgen05` (UMMA) or Hopper `wgmma` (no TMEM); use warp-level `mma.sync` (`kind::mxf8f6f4` 2× FP8, `kind::mxf4nvf4` NVFP4, BF16 `m16n8k16`) + `ldmatrix` + TMA (`UTMALDG`), SMEM `<= 101 KB`.
- **Toolchain (`source env.sh`)**: `CUDA_HOME=/usr/local/cuda-12.8` (`nvcc 12.8.93`), `CUDAHOSTCXX=/usr/bin/g++-14` (host C++20, CUDA `.cu` C++17), `CMake 3.28+`, `Python 3.12+`.

---

## 2. `Qwen/Qwen4-35B-A3B` Official Tensor Contract

Source of truth: `$QWEN4_BENCH_DIR/models/qwen4_config.json` (read-only).

| Component | Exact Dimensions & Contract |
| :--- | :--- |
| **Backbone** | `hidden_size = 2048`, `num_hidden_layers = 40` (`10 x (3 x GDN + 1 x QSA)`, `interval = 4`), `vocab_size = 248320`, `max_position_embeddings = 1048576` (1M native), `rope_theta = 1e7` |
| **MoE** | `256` routed experts (`top_k = 8`, `moe_intermediate_size = 512`) + `1` shared expert (`shared_expert_intermediate = 512`) |
| **Gated DeltaNet (30L, asymmetric GVA)** | `linear_num_key_heads = 16`, `linear_key_head_dim = 128`, `linear_num_value_heads = 32`, `linear_value_head_dim = 128`, `conv = 4`; FP32 recurrent state = `2 MiB/layer` (`60 MiB` constant across 30L) |
| **Qwen Sparse Attention (10L)** | `Hq = 16`, `Hkv = 2`, `D = 256`, `partial_rotary_factor = 0.25` (FP64 RoPE angle reduction up to 1M pos); Indexer: `H = 4`, `Hkv = 1`, `D = 128`, `compress_ratio = 4`, `budget = 2048` (top-512 groups) |
| **Hyper-Connections** | `hc_count = 4`, `hc_lowrank = 256` |
| **Layer-1 Engram / PLE** | `ngram_size = 3`, `ngram_vocab_base = 10M`, `heads_per_ngram = 8`, `ple_embed_dim = 2048`, `ple_layer_ids = [2]` (`10.73 GiB` 4 KiB-aligned disk sidecar) |

---

## 3. Verified RTX 5060 Ti Physical Ceilings & Reference Baselines

All read-only reference checkpoints and external baselines live under `$QWEN4_BENCH_DIR/` (never modify):
- Checkpoints: `models/qwen4_config.json`, `models/Qwen4-35B-A3B-UD-IQ2_XS/` (`12.06 GiB` + `10.73 GiB` Engram), `models/Qwen4-35B-A3B-EXL3-v2-16GB/`.
- External kernel & engine refs: `ops/quack`, `ops/ThunderKittens`, `ops/flash-linear-attention`, `engines-niche/Infernix`, `ik_llama.cpp`, `llama.cpp`, `exllamav3`.

| Operator / Workload | Measured RTX 5060 Ti Ceiling | Reference Source |
| :--- | :--- | :--- |
| **GDDR7 D2D Bandwidth** | **`382.94 GB/s`** (`float4`) / **`387.88 GB/s`** (`cudaMemcpyAsync`); read-only GEMV up to `~425 GB/s` (`95%` of `448 GB/s`) | Hardware microbench |
| **BF16 GEMM (`4096³` / `2048³`)** | **`48.97 TF`** / **`43.57 TF`** | `cuBLASLt 12.8` / `ThunderKittens` |
| **2× FP8 GEMM (`4096³` / `512x2048²`)** | **`168.84 TF`** / **`159.34 TF`** (`cuBLASLt 12.8` = `101.67 TF` Ada fallback) | `QuACK` (`MmaMXF8Op`) |
| **NVFP4 GEMM (`4096³` / `2048³`)** | **`352.75 TF`** (peak `369.64 TF`) / **`295.89 TF`** | `cuBLASLt 12.8` / `QuACK` |
| **NVFP4 8E Grouped MoE (`8x512x512x2048`)** | **`183.23 TF`** (`46.88 us`); bandwidth `308–392 GB/s` | `CUTLASS` / `Infernix` |
| **GDN Decode (`Hk=16, Hv=32, D=128`)** | **`10.10 us`** (`FLA`) / **`11.01 us`** (`383.28 GB/s`, `Infernix`) | `FLA` / `Infernix` |
| **GDN Prefill (`seq=8192`)** | `FLA` `3.49 ms` -> `Infernix` `1.563 ms` (our `gdn_prefill_wb`: **`0.824 ms`**) | `FLA` / `Infernix` |
| **QSA (`Hq=16, Hkv=2, D=256, kv=2048`)** | Decode **`17.33 us`** (`243.0 GB/s`); Prefill `890.3 us` (`38.6 TF`) | `torch.compile` / `FlashInfer` |
| **40L External E2E (16 GB)** | `ik_llama.cpp` `95.97 tok/s` (`TG128`) / `1,439 tok/s` (`PP512`); `ExLlamaV3` `4,207.5 tok/s` prefill; `llama.cpp dio` `79.61 tok/s` / `1.44 GiB` RAM | `$QWEN4_BENCH_DIR` |
