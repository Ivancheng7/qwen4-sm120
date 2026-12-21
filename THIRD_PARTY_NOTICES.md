# Third-Party Notices & Attributions

`qwen4-sm120` is released under the MIT License (see [LICENSE](LICENSE)).  
This file documents third-party code, lookup tables, model formats, and research ideas referenced or adapted by this repository.

---

## 1. ggml / llama.cpp (MIT License)

The GGUF v3 block dequantization layouts and constant lookup grid tables (`iq2xs_grid[512]`, `iq2s_grid[1024]`, `iq3xxs_grid[256]`, and associated sign/mask tables) used in:

- `kernels/qwen4_real_kernels.cu`
- `kernels/qwen4_real_decode_opt.cu`
- `kernels/qwen4_real_prefill_opt.cu`

as well as the `Q8_1` activation + `DP4A` quantized matrix-vector (`MMVQ`) kernel inspiration in `kernels/q4sm120_decode_turbo.cu`, are derived from **ggml / llama.cpp** (`https://github.com/ggml-org/ggml`, `https://github.com/ggml-org/llama.cpp`), distributed under the MIT License:

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. Qwen4-35B-A3B Model Weights & Tokenizer

This repository contains **no model weights or tokenizer binaries**.  
Users who pack or run `Qwen4-35B-A3B` weights (including official `Qwen/Qwen4-35B-A3B-FP8` checkpoints or community GGUF quantizations) must obtain those weights independently and comply with the upstream **Qwen Model License** published by Alibaba Cloud / the Qwen Team.

---

## 3. Learned 8-D Sign-Symmetric Vector Quantization (`E8P_G64`)

The `E8P_G64` (`2.125 bpw`) vector quantization design (Walsh-Hadamard incoherence rotation + 256-entry unsigned 8-D codebook + 8 sign bits) is inspired by the academic literature on incoherence-processed vector/lattice quantization (*QuIP#*, Tseng et al., 2024).

- **No GPL-3.0 code or binary codebook artifacts from `quip-sharp` are redistributed in this repository.**
- The codebook used by `kernels/q4sm120_e8p_v2.cuh`, `kernels/q4sm120_e8p_v2.cu`, and `scripts/pack_q4sm120_v2_proto.py` is **not** a mathematical $E_8$ lattice table; it is a clean-room, MIT-licensed **learned sign-symmetric 8-D VQ codebook** generated deterministically on CPU by `scripts/gen_e8p_codebook.py` (`{1,3,5,7}^8` odd-integer initialization with $\ell_2^2 \le 48$, followed by 60 float64 Lloyd-Max iterations on 400,000 i.i.d. $|\mathcal{N}(0, I_8)|$ samples using `np.random.default_rng(120)`, scaled to `uint8 ∈ [12, 127]`, SHA-256 `e5eeb02907db1c7aa13dd19efb0e391cb3c7bff59ccfa744a05611cbc998a1bf`). Verify byte-for-byte reproducibility via `python3 scripts/gen_e8p_codebook.py --verify`.

---

## 4. Research & Open-Source Benchmark References

We gratefully acknowledge the following open-source projects and papers referenced strictly as external evaluation baselines or algorithmic literature (never linked into `libqwen4_sm120`):

- **Flash Linear Attention (FLA)** — chunked WY-representation formulation for Gated DeltaNet.
- **ExLlamaV3**, **`ik_llama.cpp`**, **`llama.cpp`**, **QuACK**, and **Infernix** — external reference engines/kernels used in read-only comparative benchmarks.
- **NVIDIA CUDA Toolkit & PTX ISA** — `sm_120a` (`mma.sync`, TMA, `ldmatrix`) architecture documentation.
