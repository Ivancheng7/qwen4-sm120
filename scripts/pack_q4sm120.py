#!/usr/bin/env python3
"""
pack_q4sm120.py — Streaming Hadamard Quantizer & Packer for `.q4sm120` v1
(RTX 5060 Ti / Blackwell sm_120a Hardware-Native Binary Weight Format)

Supports two streaming modes with strict low-RAM discipline (< 2.5 GiB Host RAM):
  Mode 1 (Local Zero-Wait):
    --source gguf:/path/to/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
    Streams 1 layer at a time from local GGUF, dequantizing GGML tensors on the
    fly into NVFP4 / Hadamard HQ2_G32 / Hadamard HQ3_G32 / BF16 / F32.

  Mode 2 (Official BF16/FP8 Streaming Shard Mode, Resume-Safe):
    --source ms:Qwen/Qwen4-35B-A3B-FP8   (ModelScope fast mirror)
    --source hf:Qwen/Qwen4-35B-A3B-FP8   (HuggingFace)
    Streams 1 safetensors shard at a time:
      download temp shard -> FP8/BF16 decode -> WHT + quantize -> write payload
      -> update JSON manifest -> delete temp shard immediately.

  Verifier & Engram Sidecar:
    --verify /path/to/model.q4sm120
    --pack-engram /path/to/ngram_embedding.safetensors --out /path/to/model.engram4k
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import fcntl
import gc
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch


@contextlib.contextmanager
def gpu_lock(lock_path: Optional[str]) -> Iterator[None]:
    """Acquire exclusive flock ONLY during short GPU quantization bursts (never during downloads)."""
    if not lock_path:
        yield
        return
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

# =============================================================================
# Binary Format Constants (100% ABI-Matched to include/qwen4_sm120/q4sm120_format.h)
# =============================================================================
Q4SM120_MAGIC = b"Q4SM120\x00"
Q4SM120_ENGRAM_MAGIC = b"Q4ENG4K\x00"
Q4SM120_VERSION = 1
Q4SM120_HEADER_BYTES = 4096
Q4SM120_ENTRY_BYTES = 256
Q4SM120_ALIGNMENT = 4096
Q4SM120_NAME_MAX = 128

DTYPE_F32 = 0
DTYPE_BF16 = 1
DTYPE_F16 = 2
DTYPE_NVFP4 = 3
DTYPE_HQ2_G32 = 4
DTYPE_HQ3_G32 = 5
DTYPE_FP8_E4M3 = 6
DTYPE_IQ4_NL = 100

DTYPE_NAMES = {
    DTYPE_F32: "F32",
    DTYPE_BF16: "BF16",
    DTYPE_F16: "F16",
    DTYPE_NVFP4: "NVFP4",
    DTYPE_HQ2_G32: "HQ2_G32",
    DTYPE_HQ3_G32: "HQ3_G32",
    DTYPE_FP8_E4M3: "FP8_E4M3",
    DTYPE_IQ4_NL: "IQ4_NL",
}

TFLAG_NONE = 0
TFLAG_HADAMARD_K = 1 << 0
TFLAG_EXPERT_STACKED = 1 << 1
TFLAG_HOST_ONLY = 1 << 2
TFLAG_GPU_RESIDENT = 1 << 3

SOURCE_UNKNOWN = 0
SOURCE_LOCAL_GGUF = 1
SOURCE_LOCAL_EXL3 = 2
SOURCE_OFFICIAL_FP8 = 3
SOURCE_OFFICIAL_BF16 = 4

# =============================================================================
# Compressed GGML IQ Lookup Tables (Bit-Exact with llama.cpp / qwen4_real_kernels.cu)
# =============================================================================
_IQ2XS_GRID_B64 = (
    "eNp1V9GV5DAI+3ULqkH99zcTkDA48e7LcZtJbBCS8KyVP1QE5g0qYmE8QEVwvkBFYC6ApQW0EBX/j42FqQjMjbD4"
    "uSEV/0+NBLAwEvm/NhKCLidGxeepnigVn3R64lTE4mchVHxe64Vh4btAUp+r0EvBvp6HOwBY+AQCS0AcgDzbd0D+"
    "/5ANk9WT8SINMCpGFQ3A2P0DSCoGjA1YLAyAeQDtrW5AGwtfBh4Lnw1wymcjkDtXQ1zS2ZCHRr0xdIMQlKhGuTfO"
    "yRcVDcrZyOgKN5SvxvJkOpnrZjT0t8arhBVlDEVwEOG/DXU/IoaKUZiAkzBuFjAJhMHGTSSXCkxiYXRrE4wkOqVu"
    "hDN0wCSgf08i+s6LkEVERKSi33TKvBKVg7BupblpDjiDk8jOyMXEYp3Ykc4muDO/Er0IHrXEemyVnsTnKQDEi/lR"
    "E4JTIQohhEc+9GnCMHWd8urcK7d9C8dIX4WTrK0OXAXEjMAUkn9PQbmTp7BAfgosEYo3IyIBKSYwMXouDgF2E+Y2"
    "i2hafs7MzAINhWqyUY9TWO4K8k+9xc3ENYeLh0EJ3JVjjt9i8Cl8I4Q5FqEti/GnMUDuiTnGXkbhm5hjppRzGgjm"
    "GHgZCcTm7MhW3GksVMS01zIao4Fpc6VcZ4FpW5Xb3ZCm0l8GhSH3R2tdxkkJrd0NDFNmrwkLqHdImbBMYNWW6Bkm"
    "3UPsur8azUoZmPSp1F9GSA4HuxkjJswFdq68DZLnCUDIMdVQzngaJ+Y2ydcsY4uyGyurSupvov1nZYOQE6wZMXzo"
    "yeFiY0aahDxU9VD1fCx0NXDlTp9e0gQ13Zuxh2eFlehoEIwvl6ANvsic2o0KkIwD9lk2TD8SpMi5cnYDcj49M79m"
    "+GtFDQoXdg4MH05c8G1w2FltjnqxALICeBkwG0AcA4dj8LD26q67AT4Hkzauzm/30DEjh88eXFJkCi1nbyBM97QG"
    "2UrKOYt8etUE8ajTMLEJerwsf5JRTKGQK0LcBqMKYtmnbDLLqdNGMSP33gPUTC+HsYxTK0nQvB9LUDHZKYtjMC4o"
    "lmJHSXDpQ9OOa4/8RqtqLTlbrDbUirFaO0GbbKtIwPNkvb9qoQkkksycQxnuRD/csy2hiV5Xop9H0TxyEW3w67E6"
    "kfnnB+/mPr4="
)

_IQ2S_GRID_B64 = (
    "eNqFmWF25DAIg//6CjoD979fG5sPI2bS7r48tttJYoOQhGet8ycySv4fkVFL9oHIqPAbIqPkD9DKB+SDIuPvx+zB"
    "kVHyF2mFvTAyKnwBkfH3LluQlr4u7PfHc1/kz3mx4Mj43NU3EBmfZfYNacXXjUXG5+N9o1qyDUdGhSdAykRE/rwy"
    "ISMxkVHKuOJrorieh/XEaelrAp/0RKalJzQyPtvtCX620RP9PO48xxMf6yRePflsjpe1gkTGnZ1WoL3aVqjIuN/S"
    "ChcZd9laISOjlqywkXGnvxU6Mu40t6UBgMiocEDstJx151Yi7wsDDLXhAkCRUUsGqMi4l9MAtl+nk3i11AG8yLg/"
    "1oAYGSUHplZ8BWhklBKwkT8vfQUwpaPWXAoHtuQAlxzoWnLAJzPsVP3RAGCe3HIBktU3Ffny1igb3XH6IqGn3kCR"
    "cVe5NVRk3NmMzF7kbiN32Rpv/zayrSJ5qkF9NmRk3LBtDbrh2Bp0wyUSJpFwsMYN9VbaC2sNrSVr7FhhDR6j0Z+7"
    "eysuIy/VHpaxqAqsgEXGQsrFXYKgFJIThgz9oBh0XiKJ1VEFii51LKvWJRzJiUeZpUlAQERyQiKn/IWgIuOhmUtY"
    "kfHQySUw7iQFkfHQwCW2yHja+xIdb5yEB6RPO14CZGUQISsk9WCSmh7Y3x1MgjywvTuDMNnhG2HSYnAiPUxGVicn"
    "SKQRK00BwZLB1Tddi7vEGxlPGi8Rk/lJyFAAt5403ApNwqZiq3Ehvd2JnNxyQexUehI8FMTSIXwQMYkfhLwJAFuH"
    "M0HSFASQ9SYMD7915NGaoWY2mnCwVy6QunqTxi3JTlRD8hWYMGQXFTRKVispmkAHTGGiI6ZAPSp0nhd/CtWT3C5Y"
    "SAJQQovouNVFt1zgFTbIPtJ10aFT8AAloJjCd9TnCmCkANLhUwjp9cLickFE4qollr4KJJbqTShLg/LvWWikb42U"
    "mC6k+Yna0vkkTAS1h5q5bYJLT2FaEPu67hsv+TaBhkymUJ/kd8F2Zw1FUAKYcgo6zDmFPXbbXoHHil6hlwm+Nlyv"
    "8Bc1rWZGGzNPY3CTfH6AuUsadzridEf3DmAV43AfsaN8LGUMZegog0FF5WMkvVXKsdzklBEBCfLxDvEpxVlOipBa"
    "GReQVGTg41YZGopFMUhmJcvHopIGWk8+xqDic0xBdVVY8bGiqE4+NhTy5eNAKes0VHQIbAu7yu17GS25Da+t0WHS"
    "MGAyO1zSSBfJ7W0ZNLmNLYMGGuR2s6Aqt5OlZXKbWJ0vt4OV4+W2rlp5uV3DnpURlNuuMoQwy7BX006VUZTbo5Iw"
    "uf0pppLbmuLsaSypgdx+1COm4dxq35zTmwGFIeUyX0uaxlQuz60FNtC2unZnRibl8liMjEfCQ+DkpsEFe0Puprzd"
    "E4IXIwzzy+WlUl7FyUXK5eDjpCFpfNL3q6FGceQ0WaVeTnOT1kpr5TRWXLKcliYN1Zbk9FKmbRp4FBHzgLWQ00CR"
    "9fK2LZJY3o4FWkAmb6tKBi+Rt0ddc0CQw/djUJDDrFppDg5yWFTuHoHrg4S8fGVJ5WUp6MjTXZ5sDh6wnDw9tec5"
    "kMi38zGYgBr5a4s65sAi//XH4MI/5gATW5E/BxmcETdiQXnAHHR44Bx4zjBzTTkv+m8A2q72vD/6QMQCl51+3wGJ"
    "VmfhzDRsYA5ObAguYmPvA5WfzGFSSACiTCLmwEVi3gYv7S19HcCaa82EtMGMxDISkOA5qJHwt4GNQrwNblhUigSl"
    "VjVOx1UhS2nS2nDvTl0b9LaXjeNJesGXf/3C1y01CAIEKIOlMKsVkpd9XVGDItwAYMAqNeGaAEIhARJKiblafpxe"
    "QKO0AK7Ey4+1C4iQHICk6bkKXFnkI+d3UKVD83i2gAylAuhS8NQQAL76SN4Av7pktgYAsjTC8mO9agw0nwYpLswl"
    "src7KPsJMmpKQ6F2NFZJRG6VRnsbrCObiuLPQVun2z4G7kLNsmODatzaba6SSZCGLseTZmGTYBsXD4ceDvQj5TAC"
    "wDExvi0fz4og3gZ5JlGIg5VBIHPQB3NvA/8kGqQZwpmDf9rfIqK3AwCYYvUvLa/9qkxCYPOgAEJ7OzA4hwGX8P47"
    "QIAIIZs4m9+02IlxHjDESWXNuDrVrOE7V1EnAkmLdQABwfKtLXRW31LmlxAQ7zyoKCgdZihzelIZ9ztJjhxWPyWK"
    "PCXi5nm6cf8Jwb8deBykxb2yrCUlmYaoL1/rjOq8XmeEyR6tI6z6mK+2LS0/ln9+AIHIjsQ="
)

_IQ3XXS_GRID_B64 = (
    "eNpFkzEOQzEIQxdGRkZGRkZm7n+sPpMv9UdW0jQBYxwzswAF3M0SrL/NAJ7M/Jlr1sAZCXQ4gIdbx7sYwMut+h9E"
    "o4D7CxjAMyzBAm9m0BsXeYGSBuhgvUnoYiqrYu6CS3G+ON+cb/KCbuscqxnurxUYkLXms8c4H31RFh3RuGJI4wW+"
    "kFecGOtTkRFvIVa6raFNS1b7io9PAM/0KTCsYdHAGkR7gUEc32Z/CIFI9YSSOv4kPNEk1cRLiv6XWFShd2KKgYZS"
    "J6EWoPmJrOt+0Z/g+tCaRgQyPeKqvvw1oUBnISNA9Q06Ws2+OrvsbaBldL1i7Sp/RauVaJY97H3Ni6+BGkWSASqN"
    "zVMbCiQE+wTTR6Noa7FHJ66TDePObpj5pEYiaiaGGLnhlKtOZoAFoItFFrPElYRhwASW4DcJuqDDEW+cNEWF2ukz"
    "FU4qOSDkgtRsNOwzGC4dIRw63PZj/4SidA0cBOHCxoTdkqPbU6YcVN0Ts8LIajOgRgbw0aBP/A4UvApH7HSRZr2i"
    "ba/Deg2QWZ6hDP0aA0N4neHlRiUTM71YCKwEs0lSSJm6V6zXhheRZPYHxKhj+Q=="
)

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

# Lazily decoded IQ grids
_IQ_GRIDS: Dict[str, np.ndarray] = {}


def _get_iq_grids() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if "iq2xs" not in _IQ_GRIDS:
        raw_2xs = zlib.decompress(base64.b64decode(_IQ2XS_GRID_B64))
        _IQ_GRIDS["iq2xs"] = np.frombuffer(raw_2xs, dtype=np.uint64).view(np.uint8).reshape(512, 8).astype(np.float32)
        raw_2s = zlib.decompress(base64.b64decode(_IQ2S_GRID_B64))
        _IQ_GRIDS["iq2s"] = np.frombuffer(raw_2s, dtype=np.uint64).view(np.uint8).reshape(1024, 8).astype(np.float32)
        raw_3xxs = zlib.decompress(base64.b64decode(_IQ3XXS_GRID_B64))
        _IQ_GRIDS["iq3xxs"] = np.frombuffer(raw_3xxs, dtype=np.uint32).view(np.uint8).reshape(256, 4).astype(np.float32)
    return _IQ_GRIDS["iq2xs"], _IQ_GRIDS["iq2s"], _IQ_GRIDS["iq3xxs"]


# =============================================================================
# Host RAM Telemetry
# =============================================================================
def get_host_ram_mib() -> Tuple[float, float]:
    """Return (VmRSS_MiB, VmHWM_MiB) from /proc/self/status."""
    rss = hwm = 0.0
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / 1024.0
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return rss, hwm


def align_up(n: int, align: int = Q4SM120_ALIGNMENT) -> int:
    return (n + align - 1) & ~(align - 1)


# =============================================================================
# Orthonormal Walsh-Hadamard Transform (H_32 / H_64, Exact with CUDA __shfl_xor_sync)
# =============================================================================
_WHT_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}


def get_hadamard_matrix(block_size: int, device: torch.device) -> torch.Tensor:
    key = (block_size, str(device))
    if key in _WHT_CACHE:
        return _WHT_CACHE[key]
    assert block_size > 0 and (block_size & (block_size - 1)) == 0
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < block_size:
        h = np.block([[h, h], [h, -h]]) / math.sqrt(2.0)
    t = torch.from_numpy(h.astype(np.float32)).to(device=device)
    _WHT_CACHE[key] = t
    return t


@torch.no_grad()
def wht_rotate_k(w: torch.Tensor, block_size: int) -> torch.Tensor:
    """Apply orthonormal Walsh-Hadamard H_B along the last dimension K."""
    if block_size <= 0:
        return w
    orig_shape = w.shape
    K = orig_shape[-1]
    assert K % block_size == 0, f"K={K} not divisible by wht_block={block_size}"
    H = get_hadamard_matrix(block_size, w.device)
    out = w.reshape(-1, block_size) @ H
    return out.reshape(orig_shape)


# =============================================================================
# Hardware-Native Quantizers & Reference Dequantizers
# =============================================================================
_E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
_E2M1_MID = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)
_E2M1_ALL = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


@torch.no_grad()
def quantize_nvfp4(w: torch.Tensor) -> Tuple[bytes, bytes, float]:
    """
    Quantize FP32 tensor [..., K] (K % 16 == 0) into Blackwell-native NVFP4:
      - data   : [rows, K/2]  uint8 (low nibble = even k, high nibble = odd k)
      - scales : [rows, K/16] uint8 UE4M3 (positive float8_e4m3fn)
      - tensor_scale : FP32 global scale
    100% bit-compatible with `gemm_nvfp4_wb` & `cvt.rn.f16x2.e2m1x2`.
    """
    dev = w.device
    K = w.shape[-1]
    assert K % 16 == 0, f"NVFP4 requires K % 16 == 0, got {K}"
    w2d = w.reshape(-1, K).float()
    rows = w2d.shape[0]

    amax = float(w2d.abs().max().item())
    if amax == 0.0 or not math.isfinite(amax):
        data = bytes(rows * (K // 2))
        scales = bytes(rows * (K // 16))
        return data, scales, 1.0

    # Official NVIDIA NVFP4 two-level scaling: S_enc = amax / (6 * 448)
    tensor_scale = max(amax / (6.0 * 448.0), 1e-12)

    mid = _E2M1_MID.to(dev)
    chunk_rows = max(1, min(rows, 16384))
    data_chunks = []
    scale_chunks = []

    for r0 in range(0, rows, chunk_rows):
        sub = w2d[r0 : r0 + chunk_rows]  # [R, K]
        g = sub.reshape(-1, K // 16, 16)
        g_amax = g.abs().amax(dim=-1)  # [R, K//16]
        s_raw = (g_amax / (6.0 * tensor_scale)).clamp(0.0, 448.0)
        s_fp8 = s_raw.to(torch.float8_e4m3fn)
        s_u8 = s_fp8.view(torch.uint8)
        # Ensure non-negative & never NaN (0x7F)
        s_u8 = torch.where(s_u8 == 0x7F, torch.tensor(0x7E, dtype=torch.uint8, device=dev), s_u8)
        s_f32 = s_u8.view(torch.float8_e4m3fn).float() * tensor_scale

        # Normalize to [-6, 6]
        safe_s = torch.where(s_f32 > 0.0, s_f32, torch.ones_like(s_f32))
        norm = torch.where(s_f32.unsqueeze(-1) > 0.0, g / safe_s.unsqueeze(-1), torch.zeros_like(g))
        sign = (norm < 0.0).to(torch.uint8) << 3
        mag = norm.abs().clamp(0.0, 6.0)
        # Round to nearest E2M1 magnitude code 0..7
        code = torch.bucketize(mag, mid, right=False).to(torch.uint8)
        nib = (sign | code).reshape(-1, K // 2, 2)
        packed = nib[..., 0] | (nib[..., 1] << 4)
        data_chunks.append(packed.cpu().numpy().tobytes())
        scale_chunks.append(s_u8.cpu().numpy().tobytes())

    return b"".join(data_chunks), b"".join(scale_chunks), float(tensor_scale)


@torch.no_grad()
def dequantize_nvfp4(data_b: bytes, scale_b: bytes, tensor_scale: float, shape: Tuple[int, ...], device: torch.device) -> torch.Tensor:
    K = shape[-1]
    rows = int(math.prod(shape[:-1]))
    lut = _E2M1_ALL.to(device)
    packed = torch.from_numpy(np.frombuffer(data_b, dtype=np.uint8).copy()).to(device).reshape(rows, K // 2)
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    nib = torch.stack([lo, hi], dim=-1).reshape(rows, K // 16, 16).long()
    vals = lut[nib]
    s_u8 = torch.from_numpy(np.frombuffer(scale_b, dtype=np.uint8).copy()).to(device).reshape(rows, K // 16)
    s_f32 = s_u8.view(torch.float8_e4m3fn).float() * float(tensor_scale)
    return (vals * s_f32.unsqueeze(-1)).reshape(shape)


@torch.no_grad()
def quantize_hq2_g32(
    w_rot: torch.Tensor, mse_grid: bool = True, fixed_tensor_scale: Optional[float] = None
) -> Tuple[bytes, bytes, float]:
    """
    Quantize Hadamard-rotated FP32 tensor [..., K] (K % 32 == 0) into HQ2_G32:
      - data   : [rows, K/4]  uint8 (4 x 2-bit codes q in {0,1,2,3}, bits [1:0]=k0..[7:6]=k3)
      - scales : [rows, K/32] uint16 (fp16 scale s)
      - dequant: w = (q - 1.5) * s * tensor_scale
    """
    dev = w_rot.device
    K = w_rot.shape[-1]
    assert K % 32 == 0, f"HQ2_G32 requires K % 32 == 0, got {K}"
    w2d = w_rot.reshape(-1, K).float()
    rows = w2d.shape[0]

    amax = float(w2d.abs().max().item())
    if amax == 0.0 or not math.isfinite(amax):
        return bytes(rows * (K // 4)), bytes(rows * (K // 32) * 2), float(fixed_tensor_scale or 1.0)

    # Keep fp16 scales comfortably inside normal range
    if fixed_tensor_scale is not None:
        tensor_scale = float(fixed_tensor_scale)
    else:
        tensor_scale = 1.0
        if amax < 1e-3 or amax > 1e3:
            tensor_scale = amax / 4.0

    alphas = [0.55, 0.62, 0.68, 0.74, 0.80, 0.86, 0.93, 1.00] if mse_grid else [1.00]
    chunk_rows = max(1, min(rows, 16384))
    data_chunks = []
    scale_chunks = []

    for r0 in range(0, rows, chunk_rows):
        sub = (w2d[r0 : r0 + chunk_rows] / tensor_scale).reshape(-1, K // 32, 32)
        g_amax = sub.abs().amax(dim=-1, keepdim=True)  # [R, G, 1]
        base_s = (g_amax / 1.5).clamp(min=1e-7)

        best_err = torch.full((sub.shape[0], sub.shape[1]), float("inf"), device=dev)
        best_s = torch.zeros((sub.shape[0], sub.shape[1]), dtype=torch.float16, device=dev)
        best_q = torch.zeros_like(sub, dtype=torch.uint8)

        for a in alphas:
            s_cand = (base_s * a).clamp(max=65000.0).to(torch.float16)
            s_f = s_cand.float()
            safe_s = torch.where(s_f > 0.0, s_f, torch.ones_like(s_f))
            q = torch.round(sub / safe_s + 1.5).clamp(0.0, 3.0)
            rec = (q - 1.5) * s_f
            err = (sub - rec).pow(2).sum(dim=-1)
            mask = err < best_err
            best_err = torch.where(mask, err, best_err)
            best_s = torch.where(mask, s_cand.squeeze(-1), best_s)
            best_q = torch.where(mask.unsqueeze(-1), q.to(torch.uint8), best_q)

        # Zero groups stay exactly zero scale
        zero_g = (g_amax.squeeze(-1) == 0.0)
        best_s = torch.where(zero_g, torch.zeros_like(best_s), best_s)

        q4 = best_q.reshape(-1, K // 4, 4)
        packed = q4[..., 0] | (q4[..., 1] << 2) | (q4[..., 2] << 4) | (q4[..., 3] << 6)
        data_chunks.append(packed.cpu().numpy().tobytes())
        scale_chunks.append(best_s.view(torch.uint16).cpu().numpy().tobytes())

    return b"".join(data_chunks), b"".join(scale_chunks), float(tensor_scale)


@torch.no_grad()
def dequantize_hq2_g32(data_b: bytes, scale_b: bytes, tensor_scale: float, shape: Tuple[int, ...], device: torch.device) -> torch.Tensor:
    K = shape[-1]
    rows = int(math.prod(shape[:-1]))
    packed = torch.from_numpy(np.frombuffer(data_b, dtype=np.uint8).copy()).to(device).reshape(rows, K // 4)
    q = torch.stack(
        [(packed >> 0) & 3, (packed >> 2) & 3, (packed >> 4) & 3, (packed >> 6) & 3],
        dim=-1,
    ).reshape(rows, K // 32, 32).float()
    s = torch.from_numpy(np.frombuffer(scale_b, dtype=np.float16).copy()).to(device).reshape(rows, K // 32, 1).float()
    return ((q - 1.5) * s * float(tensor_scale)).reshape(shape)


@torch.no_grad()
def quantize_hq3_g32(
    w_rot: torch.Tensor, mse_grid: bool = True, fixed_tensor_scale: Optional[float] = None
) -> Tuple[bytes, bytes, bytes, float]:
    """
    Quantize Hadamard-rotated FP32 tensor [..., K] (K % 32 == 0) into HQ3_G32 (2+1 split bitplanes):
      - data (q_lo) : [rows, K/4]  uint8 (low 2 bits of q in {0..7}, 4 weights/byte)
      - aux  (q_hi) : [rows, K/8]  uint8 (high 1 bit of q, bit i = k_i, 8 weights/byte)
      - scales      : [rows, K/32] uint16 (fp16 scale s)
      - dequant     : w = (q - 3.5) * s * tensor_scale
    """
    dev = w_rot.device
    K = w_rot.shape[-1]
    assert K % 32 == 0, f"HQ3_G32 requires K % 32 == 0, got {K}"
    w2d = w_rot.reshape(-1, K).float()
    rows = w2d.shape[0]

    amax = float(w2d.abs().max().item())
    if amax == 0.0 or not math.isfinite(amax):
        return bytes(rows * (K // 4)), bytes(rows * (K // 8)), bytes(rows * (K // 32) * 2), float(fixed_tensor_scale or 1.0)

    if fixed_tensor_scale is not None:
        tensor_scale = float(fixed_tensor_scale)
    else:
        tensor_scale = 1.0
        if amax < 1e-3 or amax > 1e3:
            tensor_scale = amax / 4.0

    alphas = [0.68, 0.74, 0.80, 0.86, 0.92, 0.96, 1.00] if mse_grid else [1.00]
    chunk_rows = max(1, min(rows, 16384))
    lo_chunks = []
    hi_chunks = []
    scale_chunks = []

    for r0 in range(0, rows, chunk_rows):
        sub = (w2d[r0 : r0 + chunk_rows] / tensor_scale).reshape(-1, K // 32, 32)
        g_amax = sub.abs().amax(dim=-1, keepdim=True)
        base_s = (g_amax / 3.5).clamp(min=1e-7)

        best_err = torch.full((sub.shape[0], sub.shape[1]), float("inf"), device=dev)
        best_s = torch.zeros((sub.shape[0], sub.shape[1]), dtype=torch.float16, device=dev)
        best_q = torch.zeros_like(sub, dtype=torch.uint8)

        for a in alphas:
            s_cand = (base_s * a).clamp(max=65000.0).to(torch.float16)
            s_f = s_cand.float()
            safe_s = torch.where(s_f > 0.0, s_f, torch.ones_like(s_f))
            q = torch.round(sub / safe_s + 3.5).clamp(0.0, 7.0)
            rec = (q - 3.5) * s_f
            err = (sub - rec).pow(2).sum(dim=-1)
            mask = err < best_err
            best_err = torch.where(mask, err, best_err)
            best_s = torch.where(mask, s_cand.squeeze(-1), best_s)
            best_q = torch.where(mask.unsqueeze(-1), q.to(torch.uint8), best_q)

        zero_g = (g_amax.squeeze(-1) == 0.0)
        best_s = torch.where(zero_g, torch.zeros_like(best_s), best_s)

        q_lo = (best_q & 3).reshape(-1, K // 4, 4)
        packed_lo = q_lo[..., 0] | (q_lo[..., 1] << 2) | (q_lo[..., 2] << 4) | (q_lo[..., 3] << 6)

        q_hi = ((best_q >> 2) & 1).reshape(-1, K // 8, 8)
        packed_hi = (
            q_hi[..., 0]
            | (q_hi[..., 1] << 1)
            | (q_hi[..., 2] << 2)
            | (q_hi[..., 3] << 3)
            | (q_hi[..., 4] << 4)
            | (q_hi[..., 5] << 5)
            | (q_hi[..., 6] << 6)
            | (q_hi[..., 7] << 7)
        )
        lo_chunks.append(packed_lo.cpu().numpy().tobytes())
        hi_chunks.append(packed_hi.cpu().numpy().tobytes())
        scale_chunks.append(best_s.view(torch.uint16).cpu().numpy().tobytes())

    return b"".join(lo_chunks), b"".join(hi_chunks), b"".join(scale_chunks), float(tensor_scale)


@torch.no_grad()
def dequantize_hq3_g32(
    lo_b: bytes, hi_b: bytes, scale_b: bytes, tensor_scale: float, shape: Tuple[int, ...], device: torch.device
) -> torch.Tensor:
    K = shape[-1]
    rows = int(math.prod(shape[:-1]))
    p_lo = torch.from_numpy(np.frombuffer(lo_b, dtype=np.uint8).copy()).to(device).reshape(rows, K // 4)
    q_lo = torch.stack(
        [(p_lo >> 0) & 3, (p_lo >> 2) & 3, (p_lo >> 4) & 3, (p_lo >> 6) & 3],
        dim=-1,
    ).reshape(rows, K)
    p_hi = torch.from_numpy(np.frombuffer(hi_b, dtype=np.uint8).copy()).to(device).reshape(rows, K // 8)
    q_hi = torch.stack([(p_hi >> b) & 1 for b in range(8)], dim=-1).reshape(rows, K)
    q = (q_lo | (q_hi << 2)).reshape(rows, K // 32, 32).float()
    s = torch.from_numpy(np.frombuffer(scale_b, dtype=np.float16).copy()).to(device).reshape(rows, K // 32, 1).float()
    return ((q - 3.5) * s * float(tensor_scale)).reshape(shape)


@torch.no_grad()
def compute_sqnr_cos(ref: torch.Tensor, approx: torch.Tensor) -> Tuple[float, float, float]:
    """Return (sqnr_db, cosine_similarity, max_abs_err)."""
    r = ref.float().reshape(-1)
    a = approx.float().reshape(-1)
    diff = r - a
    sig_pow = float(torch.dot(r, r).item())
    err_pow = float(torch.dot(diff, diff).item())
    sqnr = 10.0 * math.log10(sig_pow / max(err_pow, 1e-30)) if sig_pow > 0 else 99.0
    denom = math.sqrt(max(sig_pow, 1e-30) * max(float(torch.dot(a, a).item()), 1e-30))
    cos = float(torch.dot(r, a).item()) / denom if denom > 0 else 1.0
    max_abs = float(diff.abs().max().item())
    return sqnr, cos, max_abs


# =============================================================================
# Streaming `.q4sm120` Binary Writer (Exact ABI Match to q4sm120_format.h)
# =============================================================================
class Q4sm120Writer:
    def __init__(
        self,
        out_path: str,
        max_tensors: int,
        num_layers: int,
        default_wht_block: int,
        source_kind: int,
    ):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_tensors = max_tensors
        self.num_layers = num_layers
        self.default_wht_block = default_wht_block
        self.source_kind = source_kind
        self.table_offset = Q4SM120_HEADER_BYTES
        self.data_offset = align_up(self.table_offset + max_tensors * Q4SM120_ENTRY_BYTES, Q4SM120_ALIGNMENT)
        self.entries: List[dict] = []
        self.gpu_arena_bytes = 0
        self.fp = open(self.out_path, "wb+")
        # Reserve header + directory table region
        self.fp.seek(self.data_offset)
        self.cursor = self.data_offset

    def _write_aligned_plane(self, raw: bytes) -> Tuple[int, int]:
        if not raw:
            return 0, 0
        off = align_up(self.cursor, Q4SM120_ALIGNMENT)
        if off > self.cursor:
            self.fp.write(b"\x00" * (off - self.cursor))
        self.fp.write(raw)
        n = len(raw)
        self.cursor = off + n
        end_aligned = align_up(self.cursor, Q4SM120_ALIGNMENT)
        if end_aligned > self.cursor:
            self.fp.write(b"\x00" * (end_aligned - self.cursor))
            self.cursor = end_aligned
        return off, n

    def add_tensor(
        self,
        name: str,
        dtype: int,
        flags: int,
        layer_id: int,
        wht_block: int,
        group_size: int,
        shape: Tuple[int, ...],
        tensor_scale: float,
        data_bytes: bytes,
        aux_bytes: bytes = b"",
        scale_bytes: bytes = b"",
    ) -> dict:
        assert len(self.entries) < self.max_tensors, f"Exceeded max_tensors={self.max_tensors}"
        d_off, d_len = self._write_aligned_plane(data_bytes)
        a_off, a_len = self._write_aligned_plane(aux_bytes)
        s_off, s_len = self._write_aligned_plane(scale_bytes)

        aligned_sz = (
            (align_up(d_len) if d_len else 0)
            + (align_up(a_len) if a_len else 0)
            + (align_up(s_len) if s_len else 0)
        )
        if flags & TFLAG_GPU_RESIDENT:
            self.gpu_arena_bytes += aligned_sz

        sh4 = [1, 1, 1, 1]
        for i, v in enumerate(shape):
            sh4[i] = int(v)

        rec = {
            "name": name,
            "dtype": int(dtype),
            "flags": int(flags),
            "layer_id": int(layer_id),
            "wht_block": int(wht_block),
            "group_size": int(group_size),
            "ndim": len(shape),
            "shape": sh4,
            "tensor_scale": float(tensor_scale),
            "data_offset": d_off,
            "data_bytes": d_len,
            "aux_offset": a_off,
            "aux_bytes": a_len,
            "scale_offset": s_off,
            "scale_bytes": s_len,
        }
        self.entries.append(rec)
        return rec

    def add_tensor_streaming_start(
        self,
        name: str,
        dtype: int,
        flags: int,
        layer_id: int,
        wht_block: int,
        group_size: int,
        shape: Tuple[int, ...],
        tensor_scale: float,
        data_len: int,
        aux_len: int,
        scale_len: int,
    ) -> dict:
        """Pre-allocate 4 KiB-aligned regions on disk for chunk-by-chunk expert writing."""
        assert len(self.entries) < self.max_tensors
        d_off = align_up(self.cursor) if data_len else 0
        if data_len:
            self.cursor = d_off + align_up(data_len)
        a_off = align_up(self.cursor) if aux_len else 0
        if aux_len:
            self.cursor = a_off + align_up(aux_len)
        s_off = align_up(self.cursor) if scale_len else 0
        if scale_len:
            self.cursor = s_off + align_up(scale_len)

        self.fp.truncate(self.cursor)
        self.fp.seek(self.cursor)

        aligned_sz = (
            (align_up(data_len) if data_len else 0)
            + (align_up(aux_len) if aux_len else 0)
            + (align_up(scale_len) if scale_len else 0)
        )
        if flags & TFLAG_GPU_RESIDENT:
            self.gpu_arena_bytes += aligned_sz

        sh4 = [1, 1, 1, 1]
        for i, v in enumerate(shape):
            sh4[i] = int(v)

        rec = {
            "name": name,
            "dtype": int(dtype),
            "flags": int(flags),
            "layer_id": int(layer_id),
            "wht_block": int(wht_block),
            "group_size": int(group_size),
            "ndim": len(shape),
            "shape": sh4,
            "tensor_scale": float(tensor_scale),
            "data_offset": d_off,
            "data_bytes": data_len,
            "aux_offset": a_off,
            "aux_bytes": aux_len,
            "scale_offset": s_off,
            "scale_bytes": scale_len,
        }
        self.entries.append(rec)
        return rec

    def write_at(self, offset: int, raw: bytes) -> None:
        self.fp.seek(offset)
        self.fp.write(raw)
        self.fp.seek(self.cursor)

    def finalize(self, write_sha256: bool = True) -> Tuple[int, str]:
        total_file_bytes = align_up(self.cursor, Q4SM120_ALIGNMENT)
        if total_file_bytes > self.cursor:
            self.fp.seek(self.cursor)
            self.fp.write(b"\x00" * (total_file_bytes - self.cursor))
            self.cursor = total_file_bytes

        # Pack Q4sm120FileHeader (exact offset match to q4sm120_format.h: 152 B fields + 3944 B zeros = 4096 B)
        hdr_fields = struct.pack(
            "<8s4I4Q20I3fI",
            Q4SM120_MAGIC,
            Q4SM120_VERSION,
            Q4SM120_HEADER_BYTES,
            len(self.entries),
            Q4SM120_ENTRY_BYTES,
            self.table_offset,
            self.data_offset,
            total_file_bytes,
            self.gpu_arena_bytes,
            # 20 Qwen4-35B-A3B hyperparameters:
            self.num_layers,
            2048,    # hidden_size
            256,     # num_experts
            8,       # top_k
            512,     # moe_intermediate
            512,     # shared_intermediate
            4,       # full_attn_interval
            4,       # hc_count
            256,     # hc_lowrank
            16,      # qsa_hq
            2,       # qsa_hkv
            256,     # qsa_head_dim
            16,      # gdn_hk
            32,      # gdn_hv
            128,     # gdn_head_dim
            4,       # gdn_conv_k
            1,       # ple_layer_id (0-indexed layer 1)
            16,      # ple_heads
            248320,  # vocab_size
            self.default_wht_block,
            # 3 floats + source_kind:
            1e-6,    # rms_norm_eps
            1e7,     # rope_theta
            0.25,    # partial_rotary_factor
            self.source_kind,
        )
        assert len(hdr_fields) == 152
        hdr_bytes = hdr_fields + b"\x00" * (Q4SM120_HEADER_BYTES - len(hdr_fields))
        assert len(hdr_bytes) == Q4SM120_HEADER_BYTES

        self.fp.seek(0)
        self.fp.write(hdr_bytes)

        # Pack Q4sm120TensorEntry directory at offset 4096 (exact 256 B/entry)
        self.fp.seek(self.table_offset)
        for e in self.entries:
            name_b = e["name"].encode("utf-8")[: Q4SM120_NAME_MAX - 1]
            name_b = name_b + b"\x00" * (Q4SM120_NAME_MAX - len(name_b))
            ent = struct.pack(
                "<128s2Ii3I4IfI6Q",
                name_b,
                e["dtype"],
                e["flags"],
                e["layer_id"],
                e["wht_block"],
                e["group_size"],
                e["ndim"],
                e["shape"][0],
                e["shape"][1],
                e["shape"][2],
                e["shape"][3],
                e["tensor_scale"],
                0,
                e["data_offset"],
                e["data_bytes"],
                e["aux_offset"],
                e["aux_bytes"],
                e["scale_offset"],
                e["scale_bytes"],
            )
            assert len(ent) == 224
            ent += b"\x00" * (Q4SM120_ENTRY_BYTES - len(ent))
            self.fp.write(ent)

        self.fp.flush()
        self.fp.close()

        sha = ""
        if write_sha256:
            h = hashlib.sha256()
            with open(self.out_path, "rb") as rf:
                while True:
                    chunk = rf.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    h.update(chunk)
            sha = h.hexdigest()
            with open(str(self.out_path) + ".sha256", "w") as sf:
                sf.write(f"{sha}  {self.out_path.name}\n")
        return total_file_bytes, sha


# =============================================================================
# Policy: Mixed-Precision Routed Expert Selection (<= 12.8 GiB VRAM for 40L)
# =============================================================================
def choose_expert_dtype(layer_id: int, proj: str, num_layers: int, policy: str) -> int:
    """
    proj in {"gate", "up", "down"}
    - hq2   : all HQ2_G32 (10.63 GiB 40L total)
    - hq3   : all HQ3_G32 (14.38 GiB 40L total)
    - mixed :
        40L -> HQ3_G32 on L0..L3, L36..L39, and ALL 40 down_proj; HQ2_G32 elsewhere
               (56/120 expert matrices in HQ3_G32 -> 12.38 GiB GPU VRAM <= 12.8 GiB!)
        4L dev -> HQ3_G32 on L0, L3, and all down_proj; HQ2_G32 on L1/L2 gate & up
                  (exercises BOTH HQ2_G32 and HQ3_G32 kernels in 4-layer dev pack!)
    """
    if policy == "hq2":
        return DTYPE_HQ2_G32
    if policy == "hq3":
        return DTYPE_HQ3_G32
    # mixed
    if proj == "down":
        return DTYPE_HQ3_G32
    if num_layers <= 4:
        return DTYPE_HQ3_G32 if layer_id in (0, 3) else DTYPE_HQ2_G32
    if layer_id < 4 or layer_id >= num_layers - 4:
        return DTYPE_HQ3_G32
    return DTYPE_HQ2_G32


# =============================================================================
# Mode 1: Streaming Local GGUF Reader & Exact GGML Dequantizers
# =============================================================================
GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_Q4_K = 12
GGML_Q5_K = 13
GGML_Q6_K = 14
GGML_IQ2_XS = 17
GGML_IQ3_XXS = 18
GGML_IQ4_NL = 20
GGML_IQ2_S = 22
GGML_BF16 = 30

GGML_BLOCK_INFO = {
    GGML_F32: (1, 4),
    GGML_F16: (1, 2),
    GGML_BF16: (1, 2),
    GGML_Q8_0: (32, 34),
    GGML_Q4_K: (256, 144),
    GGML_Q5_K: (256, 176),
    GGML_Q6_K: (256, 210),
    GGML_IQ2_XS: (256, 74),
    GGML_IQ3_XXS: (256, 98),
    GGML_IQ4_NL: (32, 18),
    GGML_IQ2_S: (256, 82),
}


def _get_scale_min_k4_vec(sc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized GGML get_scale_min_k4 for sc shape [..., 12] uint8 -> (scales[8], mins[8])."""
    s0_3 = (sc[..., 0:4] & 0x3F).astype(np.float32)
    m0_3 = (sc[..., 4:8] & 0x3F).astype(np.float32)
    s4_7 = ((sc[..., 8:12] & 0x0F) | ((sc[..., 0:4] >> 6) << 4)).astype(np.float32)
    m4_7 = ((sc[..., 8:12] >> 4) | ((sc[..., 4:8] >> 6) << 4)).astype(np.float32)
    scales = np.concatenate([s0_3, s4_7], axis=-1)
    mins = np.concatenate([m0_3, m4_7], axis=-1)
    return scales, mins


def _even_parity_sign_vec(bits7: np.ndarray) -> np.ndarray:
    """Compute 8-bit sign mask with even parity in bit 7 from 7-bit uint8/uint16 array."""
    b = bits7.astype(np.uint32) & 0x7F
    # popcount of 7 bits
    p = (
        ((b >> 0) & 1)
        + ((b >> 1) & 1)
        + ((b >> 2) & 1)
        + ((b >> 3) & 1)
        + ((b >> 4) & 1)
        + ((b >> 5) & 1)
        + ((b >> 6) & 1)
    ) & 1
    return (b | (p << 7)).astype(np.uint8)


def dequant_ggml_bytes(raw: bytes, ggml_type: int, n_elems: int) -> np.ndarray:
    """Vectorized bit-exact GGML block dequantizer -> 1D float32 numpy array."""
    if ggml_type == GGML_F32:
        return np.frombuffer(raw, dtype=np.float32).copy()
    if ggml_type == GGML_F16:
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    if ggml_type == GGML_BF16:
        u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
        return (u16 << 16).view(np.float32)

    bs, bsz = GGML_BLOCK_INFO[ggml_type]
    nb = n_elems // bs
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(nb, bsz)

    if ggml_type == GGML_Q8_0:
        d = buf[:, 0:2].copy().view(np.float16).astype(np.float32)  # [nb, 1]
        qs = buf[:, 2:34].view(np.int8).astype(np.float32)
        return (d * qs).reshape(n_elems)

    if ggml_type == GGML_IQ4_NL:
        d = buf[:, 0:2].copy().view(np.float16).astype(np.float32)  # [nb, 1]
        qs = buf[:, 2:18]  # [nb, 16]
        lo = KVALUES_IQ4NL[qs & 0x0F]
        hi = KVALUES_IQ4NL[qs >> 4]
        out = np.concatenate([lo, hi], axis=1)  # GGML IQ4_NL: first 16 are lo nibbles, next 16 are hi nibbles
        return (d * out).reshape(n_elems)

    if ggml_type == GGML_Q4_K:
        d = buf[:, 0:2].copy().view(np.float16).astype(np.float32)
        dmin = buf[:, 2:4].copy().view(np.float16).astype(np.float32)
        sc, mn = _get_scale_min_k4_vec(buf[:, 4:16])  # [nb, 8]
        qs = buf[:, 16:144].reshape(nb, 4, 32)
        out = np.empty((nb, 4, 64), dtype=np.float32)
        for j in range(4):
            d1 = (d * sc[:, 2 * j : 2 * j + 1])
            m1 = (dmin * mn[:, 2 * j : 2 * j + 1])
            d2 = (d * sc[:, 2 * j + 1 : 2 * j + 2])
            m2 = (dmin * mn[:, 2 * j + 1 : 2 * j + 2])
            out[:, j, 0:32] = d1 * (qs[:, j, :] & 0x0F) - m1
            out[:, j, 32:64] = d2 * (qs[:, j, :] >> 4) - m2
        return out.reshape(n_elems)

    if ggml_type == GGML_Q5_K:
        d = buf[:, 0:2].copy().view(np.float16).astype(np.float32)
        dmin = buf[:, 2:4].copy().view(np.float16).astype(np.float32)
        sc, mn = _get_scale_min_k4_vec(buf[:, 4:16])
        qh = buf[:, 16:48]  # [nb, 32]
        ql = buf[:, 48:176].reshape(nb, 4, 32)
        out = np.empty((nb, 4, 64), dtype=np.float32)
        for j in range(4):
            u1 = 1 << (2 * j)
            u2 = 2 << (2 * j)
            d1 = d * sc[:, 2 * j : 2 * j + 1]
            m1 = dmin * mn[:, 2 * j : 2 * j + 1]
            d2 = d * sc[:, 2 * j + 1 : 2 * j + 2]
            m2 = dmin * mn[:, 2 * j + 1 : 2 * j + 2]
            q1 = (ql[:, j, :] & 0x0F) + np.where((qh & u1) != 0, 16, 0)
            q2 = (ql[:, j, :] >> 4) + np.where((qh & u2) != 0, 16, 0)
            out[:, j, 0:32] = d1 * q1 - m1
            out[:, j, 32:64] = d2 * q2 - m2
        return out.reshape(n_elems)

    if ggml_type == GGML_Q6_K:
        d = buf[:, 208:210].copy().view(np.float16).astype(np.float32)  # [nb, 1]
        ql = buf[:, 0:128].reshape(nb, 2, 64)
        qh = buf[:, 128:192].reshape(nb, 2, 32)
        sc = buf[:, 192:208].view(np.int8).astype(np.float32).reshape(nb, 2, 8)
        out = np.empty((nb, 2, 128), dtype=np.float32)
        is_idx = np.arange(32) // 16  # [32]: 0 for 0..15, 1 for 16..31
        for h in range(2):
            ql0 = ql[:, h, 0:32]
            ql1 = ql[:, h, 32:64]
            qhb = qh[:, h, :]
            q1 = ((ql0 & 0x0F) | (((qhb >> 0) & 3) << 4)).astype(np.int32) - 32
            q2 = ((ql1 & 0x0F) | (((qhb >> 2) & 3) << 4)).astype(np.int32) - 32
            q3 = ((ql0 >> 4) | (((qhb >> 4) & 3) << 4)).astype(np.int32) - 32
            q4 = ((ql1 >> 4) | (((qhb >> 6) & 3) << 4)).astype(np.int32) - 32
            sch = sc[:, h, :]
            out[:, h, 0:32] = d * sch[:, is_idx + 0] * q1
            out[:, h, 32:64] = d * sch[:, is_idx + 2] * q2
            out[:, h, 64:96] = d * sch[:, is_idx + 4] * q3
            out[:, h, 96:128] = d * sch[:, is_idx + 6] * q4
        return out.reshape(n_elems)

    g2xs, g2s, g3xxs = _get_iq_grids()

    if ggml_type == GGML_IQ2_XS:
        d = buf[:, 0:2].copy().view(np.float16).astype(np.float32)  # [nb, 1]
        qs = buf[:, 2:66].copy().view(np.uint16)  # [nb, 32]
        scb = buf[:, 66:74]  # [nb, 8]
        sc_lo = (scb & 0x0F).astype(np.float32)
        sc_hi = (scb >> 4).astype(np.float32)
        # Repeat each nibble for 2 lanes -> [nb, 32]
        scn = np.stack([sc_lo, sc_lo, sc_hi, sc_hi], axis=-1).reshape(nb, 32)
        dl = d * (0.5 + scn) * 0.25  # [nb, 32]
        grid_vals = g2xs[qs & 511]  # [nb, 32, 8]
        sgn = _even_parity_sign_vec(qs >> 9)  # [nb, 32]
        bits = ((sgn[:, :, None] >> np.arange(8, dtype=np.uint8)[None, None, :]) & 1)
        signed = np.where(bits != 0, -grid_vals, grid_vals)
        return (dl[:, :, None] * signed).reshape(n_elems)

    if ggml_type == GGML_IQ2_S:
        d = buf[:, 0:2].copy().view(np.float16).astype(np.float32)
        q_lo = buf[:, 2:34].astype(np.uint16)  # [nb, 32]
        sgn = buf[:, 34:66]  # [nb, 32]
        qh_bytes = buf[:, 66:74]  # [nb, 8]
        scb = buf[:, 74:82]  # [nb, 8]
        sc_lo = (scb & 0x0F).astype(np.float32)
        sc_hi = (scb >> 4).astype(np.float32)
        scn = np.stack([sc_lo, sc_lo, sc_hi, sc_hi], axis=-1).reshape(nb, 32)
        dl = d * (0.5 + scn) * 0.25
        # q_hi for lane=(ib32*4 + l): ((qh[ib32] << (8 - 2*l)) & 0x300)
        qh_rep = np.repeat(qh_bytes.astype(np.uint16), 4, axis=1)  # [nb, 32]
        shifts = np.tile(np.array([8, 6, 4, 2], dtype=np.uint16), 8)[None, :]
        q_hi = (qh_rep << shifts) & 0x300
        grid_vals = g2s[q_lo | q_hi]  # [nb, 32, 8]
        bits = ((sgn[:, :, None] >> np.arange(8, dtype=np.uint8)[None, None, :]) & 1)
        signed = np.where(bits != 0, -grid_vals, grid_vals)
        return (dl[:, :, None] * signed).reshape(n_elems)

    if ggml_type == GGML_IQ3_XXS:
        d = buf[:, 0:2].copy().view(np.float16).astype(np.float32)
        qs = buf[:, 2:66].reshape(nb, 32, 2)
        aux = buf[:, 66:98].copy().view(np.uint32)  # [nb, 8]
        aux_rep = np.repeat(aux, 4, axis=1)  # [nb, 32]
        dl = d * (0.5 + (aux_rep >> 28).astype(np.float32)) * 0.5
        l_shifts = np.tile(np.array([0, 7, 14, 21], dtype=np.uint32), 8)[None, :]
        sgn = _even_parity_sign_vec((aux_rep >> l_shifts) & 127)
        g1 = g3xxs[qs[:, :, 0]]  # [nb, 32, 4]
        g2 = g3xxs[qs[:, :, 1]]  # [nb, 32, 4]
        grid_vals = np.concatenate([g1, g2], axis=-1)  # [nb, 32, 8]
        bits = ((sgn[:, :, None] >> np.arange(8, dtype=np.uint8)[None, None, :]) & 1)
        signed = np.where(bits != 0, -grid_vals, grid_vals)
        return (dl[:, :, None] * signed).reshape(n_elems)

    raise ValueError(f"Unsupported GGML type {ggml_type}")


class GgufReader:
    def __init__(self, path: str):
        self.path = path
        self.tensors: Dict[str, dict] = {}
        self.data_base = 0
        self._parse_header()

    @staticmethod
    def _read_str(f) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    @classmethod
    def _skip_val(cls, f, vt: int) -> None:
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if vt == 8:
            cls._read_str(f)
        elif vt == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et in sz:
                f.seek(cnt * sz[et], 1)
            else:
                for _ in range(cnt):
                    cls._skip_val(f, et)
        else:
            f.seek(sz[vt], 1)

    def _parse_header(self) -> None:
        alignment = 32
        with open(self.path, "rb") as f:
            magic = f.read(4)
            assert magic == b"GGUF", f"Not a GGUF file: {magic}"
            ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            for _ in range(n_kv):
                key = self._read_str(f)
                vt = struct.unpack("<I", f.read(4))[0]
                if key == "general.alignment" and vt == 4:
                    alignment = struct.unpack("<I", f.read(4))[0]
                else:
                    self._skip_val(f, vt)
            for _ in range(n_tensors):
                name = self._read_str(f)
                nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                tt = struct.unpack("<I", f.read(4))[0]
                off = struct.unpack("<Q", f.read(8))[0]
                # Row-major shape is reversed GGML dims
                rm_shape = tuple(int(d) for d in reversed(dims))
                self.tensors[name] = {"dims": dims, "shape": rm_shape, "type": tt, "offset": off}
            pos = f.tell()
            self.data_base = (pos + alignment - 1) & ~(alignment - 1)

    def read_tensor_f32(
        self,
        name: str,
        slice_e: Optional[Tuple[int, int]] = None,
        slice_rows: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """Read full tensor, 3D expert slice [e0:e1], or 2D row slice [r0:r1] as float32."""
        info = self.tensors[name]
        tt = info["type"]
        shape = info["shape"]
        bs, bsz = GGML_BLOCK_INFO[tt]
        with open(self.path, "rb") as f:
            if slice_e is not None:
                assert len(shape) == 3
                e0, e1 = slice_e
                E, N, K = shape
                elems_per_e = N * K
                bytes_per_e = (elems_per_e // bs) * bsz
                f.seek(self.data_base + info["offset"] + e0 * bytes_per_e)
                raw = f.read((e1 - e0) * bytes_per_e)
                arr = dequant_ggml_bytes(raw, tt, (e1 - e0) * elems_per_e)
                return arr.reshape(e1 - e0, N, K)
            elif slice_rows is not None:
                assert len(shape) == 2
                r0, r1 = slice_rows
                N, K = shape
                bytes_per_r = (K // bs) * bsz
                f.seek(self.data_base + info["offset"] + r0 * bytes_per_r)
                raw = f.read((r1 - r0) * bytes_per_r)
                arr = dequant_ggml_bytes(raw, tt, (r1 - r0) * K)
                return arr.reshape(r1 - r0, K)
            else:
                n_elems = int(math.prod(shape))
                n_bytes = (n_elems // bs) * bsz
                f.seek(self.data_base + info["offset"])
                raw = f.read(n_bytes)
                return dequant_ggml_bytes(raw, tt, n_elems).reshape(shape)


# Canonical mapping from GGUF tensor name -> (canonical_name, target_dtype_or_auto, flags)
def pack_from_gguf(args: argparse.Namespace) -> None:
    t0 = time.time()
    gguf_path = args.source[len("gguf:") :]
    reader = GgufReader(gguf_path)
    device = torch.device(args.device)

    # Parse layer range
    if "-" in args.layers:
        l0, l1 = [int(x) for x in args.layers.split("-")]
        layer_ids = list(range(l0, l1 + 1))
    else:
        layer_ids = [int(x) for x in args.layers.split(",")]
    num_layers = len(layer_ids)
    wht_block = args.wht_block

    print(f"[pack_q4sm120] Mode 1 (Local GGUF): {gguf_path}")
    print(f"  layers={layer_ids} (count={num_layers}), wht_block={wht_block}, policy={args.expert_policy}, device={device}")

    max_tensors = 16 + num_layers * 32
    writer = Q4sm120Writer(
        out_path=args.out,
        max_tensors=max_tensors,
        num_layers=num_layers,
        default_wht_block=wht_block,
        source_kind=SOURCE_LOCAL_GGUF,
    )

    ablation_stats = []

    def pack_dense(gguf_name: str, canon_name: str, target_dtype: int, layer_id: int, host_only: bool = False):
        if gguf_name not in reader.tensors:
            raise KeyError(f"Missing expected GGUF tensor: {gguf_name}")
        shape = reader.tensors[gguf_name]["shape"]
        flags = TFLAG_HOST_ONLY if host_only else TFLAG_GPU_RESIDENT

        # Stream huge 2D vocab matrices (embed_tokens / lm_head) 16K rows at a time -> keeps Host VmHWM < 2.0 GiB!
        if target_dtype == DTYPE_NVFP4 and len(shape) == 2 and shape[0] > 32768:
            rows, K = shape
            chunk = 16384
            # Pass 1: find exact global amax streaming 16K rows at a time
            amax = 0.0
            for r0 in range(0, rows, chunk):
                r1 = min(rows, r0 + chunk)
                sub_np = reader.read_tensor_f32(gguf_name, slice_rows=(r0, r1))
                amax = max(amax, float(np.abs(sub_np).max()))
                del sub_np
            t_scale = max(amax / (6.0 * 448.0), 1e-12) if amax > 0.0 else 1.0
            rec = writer.add_tensor_streaming_start(
                name=canon_name,
                dtype=DTYPE_NVFP4,
                flags=flags,
                layer_id=layer_id,
                wht_block=0,
                group_size=16,
                shape=shape,
                tensor_scale=t_scale,
                data_len=rows * (K // 2),
                aux_len=0,
                scale_len=rows * (K // 16),
            )
            mid = _E2M1_MID.to(device)
            for r0 in range(0, rows, chunk):
                r1 = min(rows, r0 + chunk)
                sub_np = reader.read_tensor_f32(gguf_name, slice_rows=(r0, r1))
                sub = torch.from_numpy(sub_np).to(device=device, dtype=torch.float32)
                g = sub.reshape(-1, K // 16, 16)
                s_raw = (g.abs().amax(dim=-1) / (6.0 * t_scale)).clamp(0.0, 448.0)
                s_u8 = s_raw.to(torch.float8_e4m3fn).view(torch.uint8)
                s_u8 = torch.where(s_u8 == 0x7F, torch.tensor(0x7E, dtype=torch.uint8, device=device), s_u8)
                s_f = s_u8.view(torch.float8_e4m3fn).float() * t_scale
                safe_s = torch.where(s_f > 0.0, s_f, torch.ones_like(s_f))
                norm = torch.where(s_f.unsqueeze(-1) > 0.0, g / safe_s.unsqueeze(-1), torch.zeros_like(g))
                sign = (norm < 0.0).to(torch.uint8) << 3
                code = torch.bucketize(norm.abs().clamp(0.0, 6.0), mid, right=False).to(torch.uint8)
                nib = (sign | code).reshape(-1, K // 2, 2)
                packed = nib[..., 0] | (nib[..., 1] << 4)
                d_b = packed.cpu().numpy().tobytes()
                s_b = s_u8.cpu().numpy().tobytes()
                writer.write_at(rec["data_offset"] + r0 * (K // 2), d_b)
                writer.write_at(rec["scale_offset"] + r0 * (K // 16), s_b)
                if args.ablate_wht and r0 == 0 and canon_name == "lm_head.weight":
                    sample_ref = sub[:4096]
                    rec_s = dequantize_nvfp4(d_b[: 4096 * (K // 2)], s_b[: 4096 * (K // 16)], t_scale, (4096, K), device)
                    sqnr, cos, mx = compute_sqnr_cos(sample_ref, rec_s)
                    ablation_stats.append(("lm_head.weight (NVFP4)", "none", sqnr, cos, mx))
                del sub_np, sub, g, packed, s_u8, d_b, s_b
            gc.collect()
            return

        arr = reader.read_tensor_f32(gguf_name)
        if target_dtype == DTYPE_F32:
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
            writer.add_tensor(canon_name, DTYPE_F32, flags, layer_id, 0, 0, shape, 1.0, raw)
        elif target_dtype == DTYPE_BF16:
            t = torch.from_numpy(arr).to(torch.bfloat16)
            raw = t.view(torch.uint16).numpy().tobytes()
            writer.add_tensor(canon_name, DTYPE_BF16, flags, layer_id, 0, 0, shape, 1.0, raw)
        elif target_dtype == DTYPE_NVFP4:
            t_dev = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
            d_b, s_b, t_scale = quantize_nvfp4(t_dev)
            if args.ablate_wht and canon_name in ("L00.gdn.in_proj_qkvz", "L03.qsa.q_proj"):
                rec = dequantize_nvfp4(d_b, s_b, t_scale, shape, device)
                sqnr, cos, mx = compute_sqnr_cos(t_dev, rec)
                ablation_stats.append((f"{canon_name} (NVFP4)", "none", sqnr, cos, mx))
            writer.add_tensor(canon_name, DTYPE_NVFP4, flags, layer_id, 0, 16, shape, t_scale, d_b, b"", s_b)
        del arr
        gc.collect()

    def pack_routed_expert(gguf_name: str, canon_name: str, proj: str, layer_id: int):
        info = reader.tensors[gguf_name]
        E, N, K = info["shape"]
        target_dtype = choose_expert_dtype(layer_id, proj, num_layers, args.expert_policy)
        flags = TFLAG_EXPERT_STACKED | TFLAG_GPU_RESIDENT
        if wht_block > 0:
            flags |= TFLAG_HADAMARD_K

        if target_dtype == DTYPE_HQ2_G32:
            d_stride = N * (K // 4)
            a_stride = 0
            s_stride = N * (K // 32) * 2
        else:
            d_stride = N * (K // 4)
            a_stride = N * (K // 8)
            s_stride = N * (K // 32) * 2

        rec = writer.add_tensor_streaming_start(
            name=canon_name,
            dtype=target_dtype,
            flags=flags,
            layer_id=layer_id,
            wht_block=wht_block,
            group_size=32,
            shape=(E, N, K),
            tensor_scale=1.0,
            data_len=E * d_stride,
            aux_len=E * a_stride,
            scale_len=E * s_stride,
        )

        # Stream 16 experts at a time -> keeps peak RAM tiny (~64 MB)!
        step_e = 16
        for e0 in range(0, E, step_e):
            e1 = min(E, e0 + step_e)
            arr = reader.read_tensor_f32(gguf_name, slice_e=(e0, e1))
            t_orig = torch.from_numpy(arr).to(device=device, dtype=torch.float32)

            # Optional WHT vs unrotated SQNR ablation on Layer 0 (HQ3) & Layer 1 (HQ2) first 8 experts
            if args.ablate_wht and e0 == 0 and ((layer_id == 0 and proj in ("gate", "down")) or (layer_id == 1 and proj == "gate")):
                w_sub = t_orig[:8]
                for wb in (0, 32, 64):
                    wr = wht_rotate_k(w_sub, wb)
                    if target_dtype == DTYPE_HQ2_G32:
                        db, sb, ts = quantize_hq2_g32(wr)
                        rec_r = dequantize_hq2_g32(db, sb, ts, w_sub.shape, device)
                        dname = "HQ2_G32"
                    else:
                        lb, hb, sb, ts = quantize_hq3_g32(wr)
                        rec_r = dequantize_hq3_g32(lb, hb, sb, ts, w_sub.shape, device)
                        dname = "HQ3_G32"
                    # Inverse WHT = WHT (orthonormal symmetric)
                    rec_orig = wht_rotate_k(rec_r, wb)
                    sqnr, cos, mx = compute_sqnr_cos(w_sub, rec_orig)
                    ablation_stats.append((f"{canon_name} ({dname})", f"WHT-{wb}" if wb else "Unrot", sqnr, cos, mx))

            t_rot = wht_rotate_k(t_orig, wht_block)
            # Keep tensor_scale = 1.0 uniformly across all expert chunks
            if target_dtype == DTYPE_HQ2_G32:
                d_b, s_b, _ = quantize_hq2_g32(t_rot, fixed_tensor_scale=1.0)
                writer.write_at(rec["data_offset"] + e0 * d_stride, d_b)
                writer.write_at(rec["scale_offset"] + e0 * s_stride, s_b)
            else:
                lo_b, hi_b, s_b, _ = quantize_hq3_g32(t_rot, fixed_tensor_scale=1.0)
                writer.write_at(rec["data_offset"] + e0 * d_stride, lo_b)
                writer.write_at(rec["aux_offset"] + e0 * a_stride, hi_b)
                writer.write_at(rec["scale_offset"] + e0 * s_stride, s_b)
            del arr, t_orig, t_rot

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 1. Global tensors
    print("  Packing global tensors (embed_tokens, lm_head, output_hc)...")
    pack_dense("token_embd.weight", "embed_tokens.weight", DTYPE_NVFP4, -1, host_only=True)
    pack_dense("output.weight", "lm_head.weight", DTYPE_NVFP4, -1, host_only=False)
    pack_dense("output_hc_norm.weight", "output_hc.norm", DTYPE_F32, -1, host_only=False)
    pack_dense("output_hc_down.weight", "output_hc.down", DTYPE_NVFP4, -1, host_only=False)
    pack_dense("output_hc_up.weight", "output_hc.up", DTYPE_NVFP4, -1, host_only=False)

    # 2. Layer-by-layer streaming
    for il in layer_ids:
        tl0 = time.time()
        p = f"L{il:02d}"
        b = f"blk.{il}"

        # Hyper-Connections
        pack_dense(f"{b}.hc_attn_norm.weight", f"{p}.hc_attn.norm", DTYPE_F32, il)
        pack_dense(f"{b}.hc_attn_down_inject.weight", f"{p}.hc_attn.down_inject", DTYPE_NVFP4, il)
        pack_dense(f"{b}.hc_attn_up.weight", f"{p}.hc_attn.up", DTYPE_NVFP4, il)
        pack_dense(f"{b}.hc_ffn_norm.weight", f"{p}.hc_ffn.norm", DTYPE_F32, il)
        pack_dense(f"{b}.hc_ffn_down_inject.weight", f"{p}.hc_ffn.down_inject", DTYPE_NVFP4, il)
        pack_dense(f"{b}.hc_ffn_up.weight", f"{p}.hc_ffn.up", DTYPE_NVFP4, il)

        # GDN vs QSA
        if il % 4 != 3:
            pack_dense(f"{b}.attn_qkv_gate.weight", f"{p}.gdn.in_proj_qkvz", DTYPE_NVFP4, il)
            pack_dense(f"{b}.ssm_beta_alpha.weight", f"{p}.gdn.in_proj_ba", DTYPE_BF16, il)
            pack_dense(f"{b}.ssm_conv1d.weight", f"{p}.gdn.conv1d", DTYPE_F32, il)
            pack_dense(f"{b}.ssm_a", f"{p}.gdn.ssm_a", DTYPE_F32, il)
            pack_dense(f"{b}.ssm_dt.bias", f"{p}.gdn.dt_bias", DTYPE_F32, il)
            pack_dense(f"{b}.ssm_norm.weight", f"{p}.gdn.norm", DTYPE_F32, il)
            pack_dense(f"{b}.ssm_out.weight", f"{p}.gdn.out_proj", DTYPE_NVFP4, il)
        else:
            pack_dense(f"{b}.attn_q.weight", f"{p}.qsa.q_proj", DTYPE_NVFP4, il)
            pack_dense(f"{b}.attn_k.weight", f"{p}.qsa.k_proj", DTYPE_NVFP4, il)
            pack_dense(f"{b}.attn_v.weight", f"{p}.qsa.v_proj", DTYPE_NVFP4, il)
            pack_dense(f"{b}.attn_output.weight", f"{p}.qsa.o_proj", DTYPE_NVFP4, il)
            pack_dense(f"{b}.attn_q_norm.weight", f"{p}.qsa.q_norm", DTYPE_F32, il)
            pack_dense(f"{b}.attn_k_norm.weight", f"{p}.qsa.k_norm", DTYPE_F32, il)
            pack_dense(f"{b}.indexer.q_proj.weight", f"{p}.qsa.indexer_q_proj", DTYPE_NVFP4, il)
            pack_dense(f"{b}.indexer.k_proj.weight", f"{p}.qsa.indexer_k_proj", DTYPE_BF16, il)
            pack_dense(f"{b}.indexer.q_norm.weight", f"{p}.qsa.indexer_q_norm", DTYPE_F32, il)
            pack_dense(f"{b}.indexer.k_norm.weight", f"{p}.qsa.indexer_k_norm", DTYPE_F32, il)

        # PLE / Engram Projection (Layer 1)
        if il == 1 and f"{b}.ple_key.weight" in reader.tensors:
            pack_dense(f"{b}.ple_key.weight", f"{p}.ple.key_proj", DTYPE_NVFP4, il)
            pack_dense(f"{b}.ple_value.weight", f"{p}.ple.value_proj", DTYPE_NVFP4, il)
            pack_dense(f"{b}.ple_conv1d.weight", f"{p}.ple.conv1d", DTYPE_F32, il)
            pack_dense(f"{b}.ple_norm_conv.weight", f"{p}.ple.norm_conv", DTYPE_F32, il)
            pack_dense(f"{b}.ple_norm_key.weight", f"{p}.ple.norm_key", DTYPE_F32, il)
            pack_dense(f"{b}.ple_norm_query.weight", f"{p}.ple.norm_query", DTYPE_F32, il)

        # MoE Router + Shared + Routed Experts
        pack_dense(f"{b}.ffn_gate_inp.weight", f"{p}.moe.router", DTYPE_BF16, il)
        pack_dense(f"{b}.ffn_gate_inp_shexp.weight", f"{p}.moe.shared_gate_inp", DTYPE_F32, il)
        pack_dense(f"{b}.ffn_gate_shexp.weight", f"{p}.moe.shared.gate", DTYPE_NVFP4, il)
        pack_dense(f"{b}.ffn_up_shexp.weight", f"{p}.moe.shared.up", DTYPE_NVFP4, il)
        pack_dense(f"{b}.ffn_down_shexp.weight", f"{p}.moe.shared.down", DTYPE_NVFP4, il)

        pack_routed_expert(f"{b}.ffn_gate_exps.weight", f"{p}.moe.routed.gate", "gate", il)
        pack_routed_expert(f"{b}.ffn_up_exps.weight", f"{p}.moe.routed.up", "up", il)
        pack_routed_expert(f"{b}.ffn_down_exps.weight", f"{p}.moe.routed.down", "down", il)

        rss, hwm = get_host_ram_mib()
        print(
            f"  [Layer {il:02d}] done in {time.time()-tl0:.2f}s | "
            f"GPU arena={writer.gpu_arena_bytes/(1024**3):.3f} GiB | "
            f"Host VmRSS={rss:.0f} MiB, VmHWM={hwm:.0f} MiB"
        )

    total_bytes, sha = writer.finalize(write_sha256=True)
    rss, hwm = get_host_ram_mib()
    print(f"\n[DONE] Wrote {args.out}")
    print(f"  Tensors       : {len(writer.entries)}")
    print(f"  File size     : {total_bytes / (1024**3):.3f} GiB ({total_bytes:,} B)")
    print(f"  GPU arena     : {writer.gpu_arena_bytes / (1024**3):.3f} GiB ({writer.gpu_arena_bytes:,} B)")
    print(f"  SHA-256       : {sha}")
    print(f"  Elapsed       : {time.time() - t0:.2f}s | Peak Host VmHWM={hwm:.1f} MiB")

    if ablation_stats:
        print("\n=== Quantization & Hadamard Rotation Ablation (Real Weights) ===")
        print(f"  {'Tensor':36s} {'Rot':8s} {'SQNR (dB)':>10s} {'Cosine':>10s} {'MaxAbs':>10s}")
        for name, rot, sqnr, cos, mx in ablation_stats:
            print(f"  {name:36s} {rot:8s} {sqnr:10.3f} {cos:10.6f} {mx:10.6f}")


# =============================================================================
# Mode 2: Official BF16 / FP8 Streaming Shard Mode (ModelScope / HuggingFace)
# =============================================================================
def _remote_base_url(source: str) -> Tuple[str, str, int]:
    if source.startswith("ms:"):
        repo = source[3:]
        base = f"https://modelscope.cn/models/{repo}/resolve/master"
    elif source.startswith("hf:"):
        repo = source[3:]
        base = f"https://huggingface.co/{repo}/resolve/main"
    else:
        raise ValueError(f"Expected ms:<repo> or hf:<repo>, got {source}")
    src_kind = SOURCE_OFFICIAL_FP8 if "FP8" in repo.upper() else SOURCE_OFFICIAL_BF16
    return repo, base, src_kind


def _curl_probe_size(url: str) -> Optional[int]:
    """Query exact Content-Length via curl HEAD (following redirects)."""
    try:
        out = subprocess.check_output(
            ["curl", "-fsSLI", "--connect-timeout", "20", "--max-time", "30", url],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        lengths = re.findall(r"(?i)^content-length:\s*(\d+)", out, flags=re.M)
        return int(lengths[-1]) if lengths else None
    except Exception:
        return None


def _curl_range_part(url: str, part_path: Path, start: int, end: int, max_retries: int = 8) -> int:
    """Download an exact inclusive byte range [start, end] with stall detection & auto-resume."""
    expected = end - start + 1
    for attempt in range(1, max_retries + 1):
        have = part_path.stat().st_size if part_path.exists() else 0
        if have == expected:
            return expected
        if have > expected:
            part_path.unlink()
            have = 0
        cur_start = start + have
        cmd = [
            "curl", "-fsSL",
            "-r", f"{cur_start}-{end}",
            "--connect-timeout", "20",
            "--speed-time", "20",
            "--speed-limit", "262144",
            "-o", str(part_path) if have == 0 else "-",
            url,
        ]
        try:
            if have == 0:
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                with open(part_path, "ab") as f_out:
                    subprocess.run(cmd, check=True, stdout=f_out, stderr=subprocess.DEVNULL)
            if part_path.exists() and part_path.stat().st_size == expected:
                return expected
        except Exception:
            pass
        if attempt < max_retries:
            time.sleep(min(15, 2 * attempt))
    raise IOError(f"Failed range {start}-{end} after {max_retries} attempts for {part_path.name}")


def _download_file(url: str, dst: Path, chunk_mb: int = 4, max_retries: int = 6, parallel_conns: int = 4) -> Tuple[int, float]:
    """
    Stall-proof parallel Range curl downloader (4 connections + 20s low-speed cutoff)
    with automatic per-chunk resume and zero Python RAM overhead.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    total_len = _curl_probe_size(url) if shutil.which("curl") else None
    if total_len is not None and total_len >= 64 * 1024 * 1024 and parallel_conns > 1:
        # 4-way parallel Range download straight to ext4 disk
        part_paths: List[Path] = []
        ranges: List[Tuple[Path, int, int]] = []
        step = (total_len + parallel_conns - 1) // parallel_conns
        for i in range(parallel_conns):
            s = i * step
            e = min(total_len - 1, s + step - 1)
            if s <= e:
                pp = dst.parent / f"{dst.name}.p{i}"
                part_paths.append(pp)
                ranges.append((pp, s, e))
        try:
            with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
                futs = [pool.submit(_curl_range_part, url, pp, s, e) for (pp, s, e) in ranges]
                for fut in futs:
                    fut.result()
            # Stitch parts into dst in 16 MiB chunks and immediately delete parts
            with open(dst, "wb") as fout:
                for pp in part_paths:
                    with open(pp, "rb") as fin:
                        shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)
                    pp.unlink()
            assert dst.stat().st_size == total_len, f"Size mismatch {dst.stat().st_size} != {total_len}"
            return total_len, max(time.time() - t0, 1e-6)
        except Exception as exc:
            print(f"    [Parallel curl fallback] {exc}; falling back to single curl -C -")
            for pp in part_paths:
                if pp.exists():
                    pp.unlink()

    # Single-stream stall-proof curl -C - fallback (also used for small files like index.json)
    if shutil.which("curl"):
        for attempt in range(1, max_retries + 1):
            try:
                cmd = [
                    "curl", "-fsSL", "-C", "-",
                    "--connect-timeout", "20",
                    "--speed-time", "25",
                    "--speed-limit", "131072",
                    "-o", str(dst),
                    url,
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                written = dst.stat().st_size
                if total_len is None or written >= total_len:
                    return written, max(time.time() - t0, 1e-6)
            except Exception as exc:
                if attempt == max_retries:
                    raise
                wait_s = min(20, 2 * attempt)
                print(f"    [Retry {attempt}/{max_retries}] curl error ({exc}); retrying in {wait_s}s...")
                time.sleep(wait_s)

    # Pure-Python urllib fallback if curl unavailable
    for attempt in range(1, max_retries + 1):
        try:
            existing = dst.stat().st_size if dst.exists() else 0
            headers = {"User-Agent": "qwen4-sm120-packer/1.0"}
            mode = "wb"
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
                mode = "ab"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=180) as resp:
                status = getattr(resp, "status", 200)
                if status == 200 and mode == "ab":
                    mode = "wb"
                    existing = 0
                written = existing
                with open(dst, mode) as out:
                    while True:
                        buf = resp.read(chunk_mb * 1024 * 1024)
                        if not buf:
                            break
                        out.write(buf)
                        written += len(buf)
                return written, max(time.time() - t0, 1e-6)
        except Exception as exc:
            if attempt == max_retries:
                raise
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError("Unreachable")


@torch.no_grad()
def dequant_fp8_block_weight(w_fp8: torch.Tensor, scale_inv: Optional[torch.Tensor]) -> torch.Tensor:
    """Dequantize official Qwen4 FP8 E4M3FN block-scaled weights -> FP32."""
    w = w_fp8.float()
    if scale_inv is None:
        return w
    s = scale_inv.float()
    if s.ndim == 0 or s.numel() == 1:
        return w * s
    # Block-wise 2D scaling (e.g. [N/128, K/128] or [N/bs_r, K/bs_c])
    N, K = w.shape
    sr, sc = s.shape
    br = (N + sr - 1) // sr
    bc = (K + sc - 1) // sc
    s_exp = s.repeat_interleave(br, dim=0).repeat_interleave(bc, dim=1)[:N, :K]
    return w * s_exp


def _build_canonical_40l_spec(wht_block: int, policy: str) -> List[dict]:
    """
    Exact 881-tensor canonical 40-layer Qwen4-35B-A3B layout matching
    include/qwen4_sm120/q4sm120_format.h and verify_q4sm120.py (0 missing/extra).
    """
    specs: List[dict] = []

    def add(name: str, dtype: int, layer_id: int, shape: Tuple[int, ...], flags: int, wb: int = 0, gs: int = 0):
        rows = int(math.prod(shape[:-1])) if len(shape) > 1 else shape[0]
        K = shape[-1] if len(shape) > 1 else 1
        if dtype == DTYPE_F32:
            d_len, a_len, s_len = int(math.prod(shape)) * 4, 0, 0
        elif dtype == DTYPE_BF16:
            d_len, a_len, s_len = int(math.prod(shape)) * 2, 0, 0
        elif dtype == DTYPE_NVFP4:
            d_len, a_len, s_len = rows * (K // 2), 0, rows * (K // 16)
            gs = 16
        elif dtype == DTYPE_HQ2_G32:
            d_len, a_len, s_len = rows * (K // 4), 0, rows * (K // 32) * 2
            gs = 32
        elif dtype == DTYPE_HQ3_G32:
            d_len, a_len, s_len = rows * (K // 4), rows * (K // 8), rows * (K // 32) * 2
            gs = 32
        else:
            raise ValueError(dtype)
        specs.append({
            "name": name, "dtype": dtype, "layer_id": layer_id, "shape": shape,
            "flags": flags, "wht_block": wb, "group_size": gs,
            "data_len": d_len, "aux_len": a_len, "scale_len": s_len,
        })

    # Globals (5)
    add("embed_tokens.weight", DTYPE_NVFP4, -1, (248320, 2048), TFLAG_HOST_ONLY)
    add("lm_head.weight", DTYPE_NVFP4, -1, (248320, 2048), TFLAG_GPU_RESIDENT)
    add("output_hc.norm", DTYPE_F32, -1, (8192,), TFLAG_GPU_RESIDENT)
    add("output_hc.down", DTYPE_NVFP4, -1, (256, 8192), TFLAG_GPU_RESIDENT)
    add("output_hc.up", DTYPE_NVFP4, -1, (8192, 256), TFLAG_GPU_RESIDENT)

    for il in range(40):
        p = f"L{il:02d}"
        # HC (6)
        add(f"{p}.hc_attn.norm", DTYPE_F32, il, (8192,), TFLAG_GPU_RESIDENT)
        add(f"{p}.hc_attn.down_inject", DTYPE_NVFP4, il, (260, 8192), TFLAG_GPU_RESIDENT)
        add(f"{p}.hc_attn.up", DTYPE_NVFP4, il, (8192, 256), TFLAG_GPU_RESIDENT)
        add(f"{p}.hc_ffn.norm", DTYPE_F32, il, (8192,), TFLAG_GPU_RESIDENT)
        add(f"{p}.hc_ffn.down_inject", DTYPE_NVFP4, il, (260, 8192), TFLAG_GPU_RESIDENT)
        add(f"{p}.hc_ffn.up", DTYPE_NVFP4, il, (8192, 256), TFLAG_GPU_RESIDENT)

        if il % 4 != 3:
            # GDN (7)
            add(f"{p}.gdn.in_proj_qkvz", DTYPE_NVFP4, il, (12288, 2048), TFLAG_GPU_RESIDENT)
            add(f"{p}.gdn.in_proj_ba", DTYPE_BF16, il, (64, 2048), TFLAG_GPU_RESIDENT)
            add(f"{p}.gdn.conv1d", DTYPE_F32, il, (8192, 4), TFLAG_GPU_RESIDENT)
            add(f"{p}.gdn.ssm_a", DTYPE_F32, il, (32,), TFLAG_GPU_RESIDENT)
            add(f"{p}.gdn.dt_bias", DTYPE_F32, il, (32,), TFLAG_GPU_RESIDENT)
            add(f"{p}.gdn.norm", DTYPE_F32, il, (128,), TFLAG_GPU_RESIDENT)
            add(f"{p}.gdn.out_proj", DTYPE_NVFP4, il, (2048, 4096), TFLAG_GPU_RESIDENT)
        else:
            # QSA (10)
            add(f"{p}.qsa.q_proj", DTYPE_NVFP4, il, (8192, 2048), TFLAG_GPU_RESIDENT)
            add(f"{p}.qsa.k_proj", DTYPE_NVFP4, il, (512, 2048), TFLAG_GPU_RESIDENT)
            add(f"{p}.qsa.v_proj", DTYPE_NVFP4, il, (512, 2048), TFLAG_GPU_RESIDENT)
            add(f"{p}.qsa.o_proj", DTYPE_NVFP4, il, (2048, 4096), TFLAG_GPU_RESIDENT)
            add(f"{p}.qsa.q_norm", DTYPE_F32, il, (256,), TFLAG_GPU_RESIDENT)
            add(f"{p}.qsa.k_norm", DTYPE_F32, il, (256,), TFLAG_GPU_RESIDENT)
            add(f"{p}.qsa.indexer_q_proj", DTYPE_NVFP4, il, (512, 2048), TFLAG_GPU_RESIDENT)
            add(f"{p}.qsa.indexer_k_proj", DTYPE_BF16, il, (128, 2048), TFLAG_GPU_RESIDENT)
            add(f"{p}.qsa.indexer_q_norm", DTYPE_F32, il, (128,), TFLAG_GPU_RESIDENT)
            add(f"{p}.qsa.indexer_k_norm", DTYPE_F32, il, (128,), TFLAG_GPU_RESIDENT)

        if il == 1:
            # PLE (6)
            add(f"{p}.ple.key_proj", DTYPE_NVFP4, il, (8192, 2048), TFLAG_GPU_RESIDENT)
            add(f"{p}.ple.value_proj", DTYPE_NVFP4, il, (2048, 2048), TFLAG_GPU_RESIDENT)
            add(f"{p}.ple.conv1d", DTYPE_F32, il, (8192, 4), TFLAG_GPU_RESIDENT)
            add(f"{p}.ple.norm_conv", DTYPE_F32, il, (8192,), TFLAG_GPU_RESIDENT)
            add(f"{p}.ple.norm_key", DTYPE_F32, il, (8192,), TFLAG_GPU_RESIDENT)
            add(f"{p}.ple.norm_query", DTYPE_F32, il, (8192,), TFLAG_GPU_RESIDENT)

        # MoE (8)
        add(f"{p}.moe.router", DTYPE_BF16, il, (256, 2048), TFLAG_GPU_RESIDENT)
        add(f"{p}.moe.shared_gate_inp", DTYPE_F32, il, (2048,), TFLAG_GPU_RESIDENT)
        add(f"{p}.moe.shared.gate", DTYPE_NVFP4, il, (512, 2048), TFLAG_GPU_RESIDENT)
        add(f"{p}.moe.shared.up", DTYPE_NVFP4, il, (512, 2048), TFLAG_GPU_RESIDENT)
        add(f"{p}.moe.shared.down", DTYPE_NVFP4, il, (2048, 512), TFLAG_GPU_RESIDENT)

        eflags = TFLAG_EXPERT_STACKED | TFLAG_GPU_RESIDENT | (TFLAG_HADAMARD_K if wht_block > 0 else 0)
        for proj, sh in [("gate", (256, 512, 2048)), ("up", (256, 512, 2048)), ("down", (256, 2048, 512))]:
            dt = choose_expert_dtype(il, proj, 40, policy)
            add(f"{p}.moe.routed.{proj}", dt, il, sh, eflags, wb=wht_block)

    assert len(specs) == 881, f"Expected 881 canonical 40L tensors, got {len(specs)}"
    return specs


def pack_official_40l_streaming(args: argparse.Namespace) -> None:
    """
    Full 40-Layer Canonical Streaming Packer (ms:Qwen/Qwen4-35B-A3B-FP8 or BF16):
      - Pre-allocates all 881 canonical 40L tensor slots (exact bijective Layer-1 contract!)
      - Downloads 1 shard at a time to ext4 --work-dir WITHOUT holding GPU lock
      - Acquires fcntl.flock(--gpu-lock) ONLY during short (~10s) GPU quantization bursts
      - Writes expert slices directly into pre-allocated [256, N, K] planes (0 RAM buffering)
      - Stages cross-shard dense halves on ext4 --work-dir/parts/ (0 RAM buffering)
      - Deletes every temp shard IMMEDIATELY in finally:
      - Logs per-layer SQNR/Cosine telemetry & supports clean --resume via manifest JSON
    """
    from safetensors import safe_open

    repo, base_url, src_kind = _remote_base_url(args.source)
    work_dir = Path(args.work_dir)
    parts_dir = work_dir / "parts"
    work_dir.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    out_path = Path(args.out)
    manifest_path = Path(str(out_path) + ".manifest.json")
    sqnr_path = Path(str(out_path) + ".sqnr_report.json")
    index_path = work_dir / f"{repo.replace('/', '_')}_index.json"
    device = torch.device(args.device)

    print(f"[pack_q4sm120] Mode 2 FULL 40L CANONICAL STREAMING: {args.source}")
    print(f"  out={out_path}, work_dir={work_dir}, gpu_lock={args.gpu_lock}, wht_block={args.wht_block}, policy={args.expert_policy}")

    if not index_path.exists():
        idx_url = f"{base_url}/model.safetensors.index.json"
        print(f"  Fetching index: {idx_url}")
        n_b, dt = _download_file(idx_url, index_path)
        print(f"  Index fetched: {n_b/1024:.1f} KiB in {dt:.2f}s")
    with open(index_path) as f:
        wm: Dict[str, str] = json.load(f)["weight_map"]

    shard_to_keys: Dict[str, List[str]] = defaultdict(list)
    for k, sh in wm.items():
        if k.startswith(("model.visual.", "mtp.")) or "ngram_embedding" in k:
            continue
        shard_to_keys[sh].append(k)
    text_shards = sorted(shard_to_keys.keys())
    print(f"  Total text shards to stream: {len(text_shards)} ({text_shards[0]} .. {text_shards[-1]})")

    specs = _build_canonical_40l_spec(args.wht_block, args.expert_policy)

    # Initialize or resume pre-allocated .q4sm120 file
    if args.resume and manifest_path.exists() and out_path.exists():
        with open(manifest_path) as mf:
            manifest = json.load(mf)
        print(f"  [RESUME] Loaded manifest with {len(manifest['completed_shards'])}/{len(text_shards)} completed shards.")
        entries = manifest["entries"]
        gpu_arena_bytes = manifest["gpu_arena_bytes"]
        data_offset = manifest["data_offset"]
        total_file_bytes = manifest["total_file_bytes"]
        filled_tensors = set(manifest.get("filled_tensors", []))
        expert_counts = defaultdict(int, manifest.get("expert_counts", {}))
        sqnr_records: List[dict] = manifest.get("sqnr_records", [])
        fp = open(out_path, "r+b")
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        table_offset = Q4SM120_HEADER_BYTES
        data_offset = align_up(table_offset + len(specs) * Q4SM120_ENTRY_BYTES, Q4SM120_ALIGNMENT)
        cursor = data_offset
        entries = []
        gpu_arena_bytes = 0
        for sp in specs:
            d_off = align_up(cursor) if sp["data_len"] else 0
            if sp["data_len"]:
                cursor = d_off + align_up(sp["data_len"])
            a_off = align_up(cursor) if sp["aux_len"] else 0
            if sp["aux_len"]:
                cursor = a_off + align_up(sp["aux_len"])
            s_off = align_up(cursor) if sp["scale_len"] else 0
            if sp["scale_len"]:
                cursor = s_off + align_up(sp["scale_len"])
            aligned_sz = (
                (align_up(sp["data_len"]) if sp["data_len"] else 0)
                + (align_up(sp["aux_len"]) if sp["aux_len"] else 0)
                + (align_up(sp["scale_len"]) if sp["scale_len"] else 0)
            )
            if sp["flags"] & TFLAG_GPU_RESIDENT:
                gpu_arena_bytes += aligned_sz
            sh4 = [1, 1, 1, 1]
            for i, v in enumerate(sp["shape"]):
                sh4[i] = int(v)
            entries.append({
                "name": sp["name"], "dtype": sp["dtype"], "flags": sp["flags"],
                "layer_id": sp["layer_id"], "wht_block": sp["wht_block"], "group_size": sp["group_size"],
                "ndim": len(sp["shape"]), "shape": sh4, "tensor_scale": 1.0,
                "data_offset": d_off, "data_bytes": sp["data_len"],
                "aux_offset": a_off, "aux_bytes": sp["aux_len"],
                "scale_offset": s_off, "scale_bytes": sp["scale_len"],
            })
        total_file_bytes = align_up(cursor, Q4SM120_ALIGNMENT)
        fp = open(out_path, "wb+")
        fp.truncate(total_file_bytes)
        fp.flush()
        filled_tensors = set()
        expert_counts = defaultdict(int)
        sqnr_records = []
        manifest = {
            "source": args.source,
            "completed_shards": [],
            "shard_stats": [],
            "entries": entries,
            "gpu_arena_bytes": gpu_arena_bytes,
            "data_offset": data_offset,
            "total_file_bytes": total_file_bytes,
            "filled_tensors": [],
            "expert_counts": {},
            "sqnr_records": [],
        }
        with open(manifest_path, "w") as mf:
            json.dump(manifest, mf)
        print(
            f"  Pre-allocated {len(entries)} canonical 40L tensors: "
            f"file={total_file_bytes/(1024**3):.3f} GiB, GPU StaticArena={gpu_arena_bytes/(1024**3):.3f} GiB"
        )

    entry_map: Dict[str, dict] = {e["name"]: e for e in entries}

    # Optional reference GGUF check for RMSNorm (+1.0 vs direct) parity verification
    gguf_norm_ref: Optional[GgufReader] = None
    _bench_dir = Path(os.environ.get("QWEN4_BENCH_DIR", str(Path(__file__).resolve().parents[2] / "qwen4-sm120-bench")))
    ref_gguf_path = os.environ.get(
        "QWEN4_REF_GGUF",
        str(_bench_dir / "models" / "Qwen4-35B-A3B-UD-IQ2_XS" / "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"),
    )
    if os.path.isfile(ref_gguf_path):
        gguf_norm_ref = GgufReader(ref_gguf_path)

    def write_at(offset: int, raw: bytes) -> None:
        fp.seek(offset)
        fp.write(raw)

    def write_canonical_tensor(canon: str, w_f32: torch.Tensor, measure_sqnr: bool = False) -> None:
        e = entry_map[canon]
        dt = e["dtype"]
        exp_shape = tuple(e["shape"][: e["ndim"]])
        if tuple(w_f32.shape) != exp_shape:
            # Handle squeezed/reshaped 1D/conv1d shapes
            if w_f32.numel() == int(math.prod(exp_shape)):
                w_f32 = w_f32.reshape(exp_shape)
            elif w_f32.ndim == 2 and tuple(w_f32.T.shape) == exp_shape:
                w_f32 = w_f32.T.contiguous()
            else:
                raise ValueError(f"{canon}: shape mismatch got {tuple(w_f32.shape)} vs expected {exp_shape}")

        if dt == DTYPE_F32:
            raw = np.ascontiguousarray(w_f32.cpu().numpy(), dtype=np.float32).tobytes()
            assert len(raw) == e["data_bytes"]
            write_at(e["data_offset"], raw)
            e["tensor_scale"] = 1.0
        elif dt == DTYPE_BF16:
            t_bf = w_f32.cpu().to(torch.bfloat16)
            raw = t_bf.view(torch.uint16).numpy().tobytes()
            assert len(raw) == e["data_bytes"]
            write_at(e["data_offset"], raw)
            e["tensor_scale"] = 1.0
        elif dt == DTYPE_NVFP4:
            t_dev = w_f32.to(device=device, dtype=torch.float32)
            d_b, s_b, t_s = quantize_nvfp4(t_dev)
            assert len(d_b) == e["data_bytes"] and len(s_b) == e["scale_bytes"]
            write_at(e["data_offset"], d_b)
            write_at(e["scale_offset"], s_b)
            e["tensor_scale"] = float(t_s)
            if measure_sqnr:
                rec = dequantize_nvfp4(d_b, s_b, t_s, exp_shape, device)
                sqnr, cos, mx = compute_sqnr_cos(t_dev, rec)
                sqnr_records.append({"tensor": canon, "layer_id": e["layer_id"], "dtype": "NVFP4", "sqnr_db": round(sqnr, 3), "cos": round(cos, 6), "max_abs": round(mx, 6)})
            del t_dev
        else:
            raise ValueError(f"Unsupported dense dtype {dt} for {canon}")
        filled_tensors.add(canon)

    def stream_vocab_nvfp4(canon: str, sf, key: str) -> None:
        """Stream 16K rows at a time from safetensors slice -> keeps Host VmHWM < 2.2 GiB!"""
        e = entry_map[canon]
        rows, K = e["shape"][0], e["shape"][1]
        sl = sf.get_slice(key)
        chunk = 16384
        amax = 0.0
        for r0 in range(0, rows, chunk):
            r1 = min(rows, r0 + chunk)
            amax = max(amax, float(sl[r0:r1].float().abs().max().item()))
        t_scale = max(amax / (6.0 * 448.0), 1e-12) if amax > 0.0 else 1.0
        e["tensor_scale"] = float(t_scale)
        mid = _E2M1_MID.to(device)
        for r0 in range(0, rows, chunk):
            r1 = min(rows, r0 + chunk)
            sub = sl[r0:r1].to(device=device, dtype=torch.float32)
            g = sub.reshape(-1, K // 16, 16)
            s_raw = (g.abs().amax(dim=-1) / (6.0 * t_scale)).clamp(0.0, 448.0)
            s_u8 = s_raw.to(torch.float8_e4m3fn).view(torch.uint8)
            s_u8 = torch.where(s_u8 == 0x7F, torch.tensor(0x7E, dtype=torch.uint8, device=device), s_u8)
            s_f = s_u8.view(torch.float8_e4m3fn).float() * t_scale
            safe_s = torch.where(s_f > 0.0, s_f, torch.ones_like(s_f))
            norm = torch.where(s_f.unsqueeze(-1) > 0.0, g / safe_s.unsqueeze(-1), torch.zeros_like(g))
            sign = (norm < 0.0).to(torch.uint8) << 3
            code = torch.bucketize(norm.abs().clamp(0.0, 6.0), mid, right=False).to(torch.uint8)
            nib = (sign | code).reshape(-1, K // 2, 2)
            packed = nib[..., 0] | (nib[..., 1] << 4)
            d_b = packed.cpu().numpy().tobytes()
            s_b = s_u8.cpu().numpy().tobytes()
            write_at(e["data_offset"] + r0 * (K // 2), d_b)
            write_at(e["scale_offset"] + r0 * (K // 16), s_b)
            if r0 == 0:
                rec_s = dequantize_nvfp4(d_b[: 4096 * (K // 2)], s_b[: 4096 * (K // 16)], t_scale, (4096, K), device)
                sqnr, cos, mx = compute_sqnr_cos(sub[:4096], rec_s)
                sqnr_records.append({"tensor": canon, "layer_id": -1, "dtype": "NVFP4", "sqnr_db": round(sqnr, 3), "cos": round(cos, 6), "max_abs": round(mx, 6)})
            del sub, g, packed, s_u8, d_b, s_b
        filled_tensors.add(canon)

    def stage_or_emit_concat(canon: str, part_idx: int, tensor: torch.Tensor) -> None:
        """Stage cross-shard concat halves on ext4 disk until both part 0 and part 1 arrive."""
        p0 = parts_dir / f"{canon}.part0.npy"
        p1 = parts_dir / f"{canon}.part1.npy"
        my_p = p0 if part_idx == 0 else p1
        np.save(str(my_p), tensor.cpu().float().numpy())
        if p0.exists() and p1.exists():
            a0 = torch.from_numpy(np.load(str(p0)))
            a1 = torch.from_numpy(np.load(str(p1)))
            full = torch.cat([a0, a1], dim=0)
            write_canonical_tensor(canon, full, measure_sqnr=(canon.endswith(".in_proj_qkvz") or canon.endswith(".hc_attn.down_inject")))
            p0.unlink()
            p1.unlink()
            del a0, a1, full

    def maybe_adjust_rmsnorm(canon: str, w: torch.Tensor, gguf_key: Optional[str]) -> torch.Tensor:
        """Verify RMSNorm weight convention (1+w vs w) against GGUF reference if available."""
        if gguf_norm_ref is not None and gguf_key and gguf_key in gguf_norm_ref.tensors:
            ref = torch.from_numpy(gguf_norm_ref.read_tensor_f32(gguf_key))
            if ref.shape == w.shape:
                e_direct = float((w - ref).abs().mean().item())
                e_plus1 = float(((w + 1.0) - ref).abs().mean().item())
                if e_plus1 < e_direct * 0.25:
                    return w + 1.0
        return w

    exp_re = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")
    layer_re = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
    t_all = time.time()

    try:
        for sh_idx, shard_name in enumerate(text_shards):
            if shard_name in manifest["completed_shards"]:
                print(f"  [Skip {sh_idx+1:02d}/{len(text_shards)}] {shard_name} already completed.")
                continue

            tmp_shard = work_dir / f"tmp_{shard_name}"
            sh_url = f"{base_url}/{shard_name}"
            print(f"  [Shard {sh_idx+1:02d}/{len(text_shards)}] Downloading {shard_name} (NO GPU lock held)...")
            dl_bytes, dl_sec = _download_file(sh_url, tmp_shard)
            dl_mbps = (dl_bytes / (1024 * 1024)) / dl_sec
            print(f"    Downloaded {dl_bytes/(1024**2):.1f} MiB in {dl_sec:.2f}s ({dl_mbps:.2f} MB/s)")

            tq0 = time.time()
            try:
                # Acquire GPU lock ONLY for the short (~10s) quantization burst!
                with gpu_lock(args.gpu_lock):
                    with safe_open(str(tmp_shard), framework="pt", device="cpu") as sf:
                        keys = set(sf.keys())
                        exp_groups: Dict[Tuple[int, str], List[Tuple[int, str]]] = defaultdict(list)
                        dense_keys: List[str] = []
                        for k in sorted(shard_to_keys[shard_name]):
                            if k.endswith("_scale_inv") or k not in keys:
                                continue
                            m = exp_re.match(k)
                            if m:
                                exp_groups[(int(m.group(1)), m.group(3))].append((int(m.group(2)), k))
                            else:
                                dense_keys.append(k)

                        # 1) Stream routed experts into exact pre-allocated [256, N, K] slots
                        for (il, proj), items in sorted(exp_groups.items()):
                            items.sort(key=lambda x: x[0])
                            canon = f"L{il:02d}.moe.routed.{proj}"
                            e = entry_map[canon]
                            dt = e["dtype"]
                            _, N, K = e["shape"][0], e["shape"][1], e["shape"][2]
                            d_stride = N * (K // 4)
                            a_stride = N * (K // 8) if dt == DTYPE_HQ3_G32 else 0
                            s_stride = N * (K // 32) * 2

                            for i0 in range(0, len(items), 16):
                                chunk = items[i0 : i0 + 16]
                                mats = []
                                eids = []
                                for eid, k_w in chunk:
                                    w_raw = sf.get_tensor(k_w)
                                    k_s = k_w + "_scale_inv"
                                    s_inv = sf.get_tensor(k_s) if k_s in keys else None
                                    mats.append(dequant_fp8_block_weight(w_raw, s_inv))
                                    eids.append(eid)
                                batch = torch.stack(mats, dim=0).to(device=device, dtype=torch.float32)
                                del mats
                                b_rot = wht_rotate_k(batch, args.wht_block)
                                if dt == DTYPE_HQ2_G32:
                                    d_b, s_b, _ = quantize_hq2_g32(b_rot, fixed_tensor_scale=1.0)
                                    for bi, eid in enumerate(eids):
                                        write_at(e["data_offset"] + eid * d_stride, d_b[bi * d_stride : (bi + 1) * d_stride])
                                        write_at(e["scale_offset"] + eid * s_stride, s_b[bi * s_stride : (bi + 1) * s_stride])
                                    if eids[0] == 0:
                                        rec_r = dequantize_hq2_g32(d_b[: 4 * d_stride], s_b[: 4 * s_stride], 1.0, (min(4, len(eids)), N, K), device)
                                        rec_o = wht_rotate_k(rec_r, args.wht_block)
                                        sqnr, cos, mx = compute_sqnr_cos(batch[: min(4, len(eids))], rec_o)
                                        sqnr_records.append({"tensor": canon, "layer_id": il, "dtype": "HQ2_G32", "sqnr_db": round(sqnr, 3), "cos": round(cos, 6), "max_abs": round(mx, 6)})
                                else:
                                    lo_b, hi_b, s_b, _ = quantize_hq3_g32(b_rot, fixed_tensor_scale=1.0)
                                    for bi, eid in enumerate(eids):
                                        write_at(e["data_offset"] + eid * d_stride, lo_b[bi * d_stride : (bi + 1) * d_stride])
                                        write_at(e["aux_offset"] + eid * a_stride, hi_b[bi * a_stride : (bi + 1) * a_stride])
                                        write_at(e["scale_offset"] + eid * s_stride, s_b[bi * s_stride : (bi + 1) * s_stride])
                                    if eids[0] == 0:
                                        rec_r = dequantize_hq3_g32(lo_b[: 4 * d_stride], hi_b[: 4 * a_stride], s_b[: 4 * s_stride], 1.0, (min(4, len(eids)), N, K), device)
                                        rec_o = wht_rotate_k(rec_r, args.wht_block)
                                        sqnr, cos, mx = compute_sqnr_cos(batch[: min(4, len(eids))], rec_o)
                                        sqnr_records.append({"tensor": canon, "layer_id": il, "dtype": "HQ3_G32", "sqnr_db": round(sqnr, 3), "cos": round(cos, 6), "max_abs": round(mx, 6)})
                                expert_counts[canon] += len(eids)
                                if expert_counts[canon] == 256:
                                    filled_tensors.add(canon)
                                del batch, b_rot

                        # 2) Pack canonical dense / global / norm / concat tensors
                        for k_w in dense_keys:
                            if k_w == "model.language_model.embed_tokens.weight":
                                stream_vocab_nvfp4("embed_tokens.weight", sf, k_w)
                                continue
                            if k_w == "lm_head.weight":
                                stream_vocab_nvfp4("lm_head.weight", sf, k_w)
                                continue
                            if k_w == "model.language_model.hyper_connection_mixer.hc_norm.weight":
                                w = maybe_adjust_rmsnorm("output_hc.norm", sf.get_tensor(k_w).float(), "output_hc_norm.weight")
                                write_canonical_tensor("output_hc.norm", w)
                                continue
                            if k_w == "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight":
                                write_canonical_tensor("output_hc.down", sf.get_tensor(k_w).float(), measure_sqnr=True)
                                continue
                            if k_w == "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight":
                                write_canonical_tensor("output_hc.up", sf.get_tensor(k_w).float(), measure_sqnr=True)
                                continue

                            lm = layer_re.match(k_w)
                            if not lm:
                                continue
                            il = int(lm.group(1))
                            subk = lm.group(2)
                            p = f"L{il:02d}"
                            w = sf.get_tensor(k_w).float()

                            # Hyper-connections
                            if subk == "attn_hyper_connection.hc_norm.weight":
                                write_canonical_tensor(f"{p}.hc_attn.norm", maybe_adjust_rmsnorm(f"{p}.hc_attn.norm", w, f"blk.{il}.hc_attn_norm.weight"))
                            elif subk == "attn_hyper_connection.input_mix_weight_down.weight":
                                stage_or_emit_concat(f"{p}.hc_attn.down_inject", 0, w)
                            elif subk == "attn_hyper_connection.block_inject_weight.weight":
                                stage_or_emit_concat(f"{p}.hc_attn.down_inject", 1, w)
                            elif subk == "attn_hyper_connection.input_mix_weight_up.weight":
                                write_canonical_tensor(f"{p}.hc_attn.up", w)
                            elif subk == "mlp_hyper_connection.hc_norm.weight":
                                write_canonical_tensor(f"{p}.hc_ffn.norm", maybe_adjust_rmsnorm(f"{p}.hc_ffn.norm", w, f"blk.{il}.hc_ffn_norm.weight"))
                            elif subk == "mlp_hyper_connection.input_mix_weight_down.weight":
                                stage_or_emit_concat(f"{p}.hc_ffn.down_inject", 0, w)
                            elif subk == "mlp_hyper_connection.block_inject_weight.weight":
                                stage_or_emit_concat(f"{p}.hc_ffn.down_inject", 1, w)
                            elif subk == "mlp_hyper_connection.input_mix_weight_up.weight":
                                write_canonical_tensor(f"{p}.hc_ffn.up", w)
                            # GDN
                            elif subk == "linear_attn.in_proj_qkv.weight":
                                stage_or_emit_concat(f"{p}.gdn.in_proj_qkvz", 0, w)
                            elif subk == "linear_attn.in_proj_z.weight":
                                stage_or_emit_concat(f"{p}.gdn.in_proj_qkvz", 1, w)
                            elif subk == "linear_attn.in_proj_b.weight":
                                stage_or_emit_concat(f"{p}.gdn.in_proj_ba", 0, w)
                            elif subk == "linear_attn.in_proj_a.weight":
                                stage_or_emit_concat(f"{p}.gdn.in_proj_ba", 1, w)
                            elif subk == "linear_attn.conv1d.weight":
                                write_canonical_tensor(f"{p}.gdn.conv1d", w.squeeze(1) if w.ndim == 3 else w)
                            elif subk == "linear_attn.A_log":
                                write_canonical_tensor(f"{p}.gdn.ssm_a", -torch.exp(w))
                            elif subk == "linear_attn.dt_bias":
                                write_canonical_tensor(f"{p}.gdn.dt_bias", w)
                            elif subk == "linear_attn.norm.weight":
                                write_canonical_tensor(f"{p}.gdn.norm", maybe_adjust_rmsnorm(f"{p}.gdn.norm", w, f"blk.{il}.ssm_norm.weight"))
                            elif subk == "linear_attn.out_proj.weight":
                                write_canonical_tensor(f"{p}.gdn.out_proj", w, measure_sqnr=(il in (0, 20, 38)))
                            # QSA
                            elif subk == "self_attn.q_proj.weight":
                                write_canonical_tensor(f"{p}.qsa.q_proj", w, measure_sqnr=True)
                            elif subk == "self_attn.k_proj.weight":
                                write_canonical_tensor(f"{p}.qsa.k_proj", w)
                            elif subk == "self_attn.v_proj.weight":
                                write_canonical_tensor(f"{p}.qsa.v_proj", w)
                            elif subk == "self_attn.o_proj.weight":
                                write_canonical_tensor(f"{p}.qsa.o_proj", w, measure_sqnr=(il in (3, 19, 39)))
                            elif subk == "self_attn.q_norm.weight":
                                write_canonical_tensor(f"{p}.qsa.q_norm", maybe_adjust_rmsnorm(f"{p}.qsa.q_norm", w, f"blk.{il}.attn_q_norm.weight"))
                            elif subk == "self_attn.k_norm.weight":
                                write_canonical_tensor(f"{p}.qsa.k_norm", maybe_adjust_rmsnorm(f"{p}.qsa.k_norm", w, f"blk.{il}.attn_k_norm.weight"))
                            elif subk == "self_attn.indexer.index_qk_proj.weight":
                                assert w.shape == (640, 2048), f"Unexpected index_qk_proj shape {w.shape}"
                                write_canonical_tensor(f"{p}.qsa.indexer_q_proj", w[:512].contiguous())
                                write_canonical_tensor(f"{p}.qsa.indexer_k_proj", w[512:640].contiguous())
                            elif subk == "self_attn.indexer.q_layernorm.weight":
                                write_canonical_tensor(f"{p}.qsa.indexer_q_norm", maybe_adjust_rmsnorm(f"{p}.qsa.indexer_q_norm", w, f"blk.{il}.indexer.q_norm.weight"))
                            elif subk == "self_attn.indexer.k_layernorm.weight":
                                write_canonical_tensor(f"{p}.qsa.indexer_k_norm", maybe_adjust_rmsnorm(f"{p}.qsa.indexer_k_norm", w, f"blk.{il}.indexer.k_norm.weight"))
                            # PLE (Layer 1)
                            elif il == 1 and subk == "ple.key_proj.weight":
                                write_canonical_tensor("L01.ple.key_proj", w, measure_sqnr=True)
                            elif il == 1 and subk == "ple.value_proj.weight":
                                write_canonical_tensor("L01.ple.value_proj", w, measure_sqnr=True)
                            elif il == 1 and subk == "ple.conv1d.weight":
                                write_canonical_tensor("L01.ple.conv1d", w.squeeze(1) if w.ndim == 3 else w)
                            elif il == 1 and subk == "ple.norm_conv.weight":
                                write_canonical_tensor("L01.ple.norm_conv", maybe_adjust_rmsnorm("L01.ple.norm_conv", w, "blk.1.ple_norm_conv.weight"))
                            elif il == 1 and subk == "ple.norm_key.weight":
                                write_canonical_tensor("L01.ple.norm_key", maybe_adjust_rmsnorm("L01.ple.norm_key", w, "blk.1.ple_norm_key.weight"))
                            elif il == 1 and subk == "ple.norm_query.weight":
                                write_canonical_tensor("L01.ple.norm_query", maybe_adjust_rmsnorm("L01.ple.norm_query", w, "blk.1.ple_norm_query.weight"))
                            # MoE
                            elif subk == "mlp.gate.weight":
                                write_canonical_tensor(f"{p}.moe.router", w)
                            elif subk == "mlp.shared_expert_gate.weight":
                                write_canonical_tensor(f"{p}.moe.shared_gate_inp", w.reshape(2048))
                            elif subk == "mlp.shared_expert.gate_proj.weight":
                                write_canonical_tensor(f"{p}.moe.shared.gate", w)
                            elif subk == "mlp.shared_expert.up_proj.weight":
                                write_canonical_tensor(f"{p}.moe.shared.up", w)
                            elif subk == "mlp.shared_expert.down_proj.weight":
                                write_canonical_tensor(f"{p}.moe.shared.down", w)
                            del w
                        fp.flush()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            finally:
                if tmp_shard.exists():
                    tmp_shard.unlink()
                gc.collect()

            q_sec = time.time() - tq0
            rss, hwm = get_host_ram_mib()
            manifest["completed_shards"].append(shard_name)
            manifest["shard_stats"].append({
                "shard": shard_name, "download_bytes": dl_bytes,
                "download_sec": round(dl_sec, 2), "download_mbps": round(dl_mbps, 2),
                "quant_sec": round(q_sec, 2), "host_vmhwm_mib": round(hwm, 1),
            })
            manifest["filled_tensors"] = sorted(filled_tensors)
            manifest["expert_counts"] = dict(expert_counts)
            manifest["sqnr_records"] = sqnr_records
            manifest["entries"] = entries
            with open(manifest_path, "w") as mf:
                json.dump(manifest, mf)
            print(
                f"    Quantized in {q_sec:.2f}s (GPU lock released) | filled={len(filled_tensors)}/881 | "
                f"Host VmRSS={rss:.0f} MiB, VmHWM={hwm:.0f} MiB | deleted {tmp_shard.name}"
            )

        # Verify 100% completeness before writing final header + directory!
        missing = sorted(set(entry_map.keys()) - filled_tensors)
        assert not missing, f"Incomplete 40L pack! Missing {len(missing)} tensors: {missing[:10]}"

        # Write Q4sm120FileHeader (4096 B) + Q4sm120TensorEntry[881] (256 B each)
        hdr_fields = struct.pack(
            "<8s4I4Q20I3fI",
            Q4SM120_MAGIC, Q4SM120_VERSION, Q4SM120_HEADER_BYTES, len(entries), Q4SM120_ENTRY_BYTES,
            Q4SM120_HEADER_BYTES, data_offset, total_file_bytes, gpu_arena_bytes,
            40, 2048, 256, 8, 512, 512, 4, 4, 256, 16, 2, 256, 16, 32, 128, 4, 1, 16, 248320, args.wht_block,
            1e-6, 1e7, 0.25, src_kind,
        )
        fp.seek(0)
        fp.write(hdr_fields + b"\x00" * (Q4SM120_HEADER_BYTES - len(hdr_fields)))
        fp.seek(Q4SM120_HEADER_BYTES)
        for e in entries:
            name_b = e["name"].encode("utf-8")[: Q4SM120_NAME_MAX - 1]
            name_b = name_b + b"\x00" * (Q4SM120_NAME_MAX - len(name_b))
            ent = struct.pack(
                "<128s2Ii3I4IfI6Q",
                name_b, e["dtype"], e["flags"], e["layer_id"], e["wht_block"], e["group_size"], e["ndim"],
                e["shape"][0], e["shape"][1], e["shape"][2], e["shape"][3], e["tensor_scale"], 0,
                e["data_offset"], e["data_bytes"], e["aux_offset"], e["aux_bytes"], e["scale_offset"], e["scale_bytes"],
            )
            fp.write(ent + b"\x00" * (Q4SM120_ENTRY_BYTES - len(ent)))
        fp.flush()
    finally:
        fp.close()

    # Compute final SHA-256 sidecar (chunked 8 MiB -> tiny RAM)
    h = hashlib.sha256()
    with open(out_path, "rb") as rf:
        while True:
            b = rf.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    sha = h.hexdigest()
    with open(str(out_path) + ".sha256", "w") as sf_out:
        sf_out.write(f"{sha}  {out_path.name}\n")

    # Summarize SQNR/Cosine by dtype
    by_dt: Dict[str, List[dict]] = defaultdict(list)
    for r in sqnr_records:
        by_dt[r["dtype"]].append(r)
    summary = {}
    for dt_name, recs in sorted(by_dt.items()):
        sqnrs = [x["sqnr_db"] for x in recs]
        coss = [x["cos"] for x in recs]
        summary[dt_name] = {
            "count": len(recs),
            "min_sqnr_db": round(min(sqnrs), 3),
            "mean_sqnr_db": round(sum(sqnrs) / len(sqnrs), 3),
            "min_cos": round(min(coss), 6),
            "mean_cos": round(sum(coss) / len(coss), 6),
        }
    with open(sqnr_path, "w") as jf:
        json.dump({"summary": summary, "records": sqnr_records}, jf, indent=2)

    rss, hwm = get_host_ram_mib()
    print(f"\n[DONE] FULL 40-LAYER OFFICIAL .q4sm120 PACK COMPLETE: {out_path}")
    print(f"  Tensors     : {len(entries)}/881 canonical")
    print(f"  File size   : {total_file_bytes / (1024**3):.3f} GiB ({total_file_bytes:,} B)")
    print(f"  GPU arena   : {gpu_arena_bytes / (1024**3):.3f} GiB ({gpu_arena_bytes:,} B)")
    print(f"  SHA-256     : {sha}")
    print(f"  Elapsed     : {(time.time() - t_all)/60.0:.2f} min | Peak Host VmHWM={hwm:.1f} MiB")
    print("  Per-dtype SQNR / Cosine summary:")
    for dt_name, st in summary.items():
        print(f"    {dt_name:8s} ({st['count']:3d} samples): min_SQNR={st['min_sqnr_db']:.3f} dB, mean_SQNR={st['mean_sqnr_db']:.3f} dB | min_cos={st['min_cos']:.6f}, mean_cos={st['mean_cos']:.6f}")


def pack_engram_from_gguf(args: argparse.Namespace) -> None:
    """
    Zero-copy stream-pack `per_layer_token_embd.weight` (160,003,584 x 128 IQ4_NL = 10.73 GiB)
    from local GGUF shard 2 into a 4 KiB-aligned `.engram4k` sidecar (< 100 MiB RAM, ~15 s).
    """
    src = args.pack_engram_gguf
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    reader = GgufReader(src)
    key = "per_layer_token_embd.weight"
    assert key in reader.tensors, f"{key} not found in {src}"
    info = reader.tensors[key]
    num_rows, head_dim = info["shape"]
    assert info["type"] == GGML_IQ4_NL and head_dim == 128, f"Unexpected Engram spec: {info}"
    num_heads = 16
    assert num_rows % num_heads == 0
    rows_per_head = num_rows // num_heads
    row_bytes = (head_dim // 32) * 18  # 72 B/row for IQ4_NL
    raw_bytes = num_rows * row_bytes
    data_bytes = align_up(raw_bytes, Q4SM120_ALIGNMENT)

    print(f"[pack_engram_gguf] Streaming {key} ({num_rows:,} x {head_dim} IQ4_NL, {raw_bytes/(1024**3):.3f} GiB) -> {out}")
    t0 = time.time()
    hdr = struct.pack(
        "<8s6I4Q",
        Q4SM120_ENGRAM_MAGIC, 1, Q4SM120_HEADER_BYTES,
        num_heads, head_dim, DTYPE_IQ4_NL, row_bytes,
        num_rows, rows_per_head, Q4SM120_HEADER_BYTES, data_bytes,
    )
    hdr += b"\x00" * (Q4SM120_HEADER_BYTES - len(hdr))
    h = hashlib.sha256()
    with open(src, "rb") as fin, open(out, "wb") as fout:
        fout.write(hdr)
        h.update(hdr)
        fin.seek(reader.data_base + info["offset"])
        rem = raw_bytes
        chunk = 64 * 1024 * 1024
        while rem > 0:
            buf = fin.read(min(rem, chunk))
            if not buf:
                raise IOError("Unexpected EOF reading GGUF Engram payload")
            fout.write(buf)
            h.update(buf)
            rem -= len(buf)
        if data_bytes > raw_bytes:
            pad = b"\x00" * (data_bytes - raw_bytes)
            fout.write(pad)
            h.update(pad)
    sha = h.hexdigest()
    with open(str(out) + ".sha256", "w") as sf:
        sf.write(f"{sha}  {out.name}\n")
    rss, hwm = get_host_ram_mib()
    print(
        f"[pack_engram_gguf] DONE in {time.time()-t0:.2f}s | size={(Q4SM120_HEADER_BYTES+data_bytes)/(1024**3):.3f} GiB | "
        f"SHA-256={sha} | Peak VmHWM={hwm:.1f} MiB"
    )


def pack_from_remote_shards(args: argparse.Namespace) -> None:
    if args.max_shards == 0 and not args.shard_filter:
        pack_official_40l_streaming(args)
        return
    """
    Mode 2: Stream official ModelScope/HF FP8 or BF16 shards 1-by-1:
      download 1 shard -> GPU/CPU Hadamard + quantize -> write to .q4sm120
      -> save resume manifest -> delete temp shard immediately.
    """
    from safetensors import safe_open

    repo, base_url, src_kind = _remote_base_url(args.source)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(str(args.out) + ".manifest.json")
    index_path = work_dir / f"{repo.replace('/', '_')}_index.json"
    device = torch.device(args.device)

    print(f"[pack_q4sm120] Mode 2 (Official Streaming Shards): {args.source}")
    print(f"  base_url={base_url}, device={device}, wht_block={args.wht_block}, policy={args.expert_policy}")

    # 1. Fetch or load cached index.json
    if not index_path.exists():
        idx_url = f"{base_url}/model.safetensors.index.json"
        print(f"  Fetching index: {idx_url}")
        n_b, dt = _download_file(idx_url, index_path)
        print(f"  Index fetched: {n_b/1024:.1f} KiB in {dt:.2f}s")
    with open(index_path) as f:
        idx = json.load(f)
    wm: Dict[str, str] = idx["weight_map"]

    # Group text keys by shard (skip pure-engram / visual / mtp unless requested)
    shard_to_keys: Dict[str, List[str]] = defaultdict(list)
    for k, sh in wm.items():
        if k.startswith("model.visual.") or k.startswith("mtp."):
            continue
        if "ngram_embedding" in k and not args.include_engram:
            continue
        shard_to_keys[sh].append(k)

    text_shards = sorted(shard_to_keys.keys())
    if args.shard_filter:
        text_shards = [s for s in text_shards if args.shard_filter in s]
    if args.max_shards > 0:
        text_shards = text_shards[: args.max_shards]

    print(f"  Selected {len(text_shards)} text shard(s) out of {len(set(wm.values()))} total repo shards.")

    # Resume manifest
    manifest = {"source": args.source, "completed_shards": [], "shard_stats": []}
    if manifest_path.exists() and args.resume:
        with open(manifest_path) as f:
            manifest = json.load(f)

    # Count output tensors for this run
    # For single-shard smoke tests, pack every complete [E,N,K] expert group or individual tensor found in the shard.
    exp_re = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")

    # Inspect which tensors we'll emit across selected shards
    writer = Q4sm120Writer(
        out_path=args.out,
        max_tensors=4096,
        num_layers=40,
        default_wht_block=args.wht_block,
        source_kind=src_kind,
    )

    ablation_stats = []
    t_all = time.time()

    for sh_idx, shard_name in enumerate(text_shards):
        if shard_name in manifest["completed_shards"]:
            print(f"  [Skip {sh_idx+1}/{len(text_shards)}] {shard_name} already in manifest.")
            continue

        tmp_shard = work_dir / f"tmp_{shard_name}"
        sh_url = f"{base_url}/{shard_name}"
        print(f"  [Shard {sh_idx+1}/{len(text_shards)}] Downloading {shard_name}...")
        dl_bytes, dl_sec = _download_file(sh_url, tmp_shard)
        dl_mbps = (dl_bytes / (1024 * 1024)) / dl_sec
        print(f"    Downloaded {dl_bytes/(1024**2):.1f} MiB in {dl_sec:.2f}s ({dl_mbps:.2f} MB/s)")

        tq0 = time.time()
        quantized_count = 0
        try:
            with safe_open(str(tmp_shard), framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                # Group experts by (layer_id, proj) present in this shard
                exp_groups: Dict[Tuple[int, str], List[Tuple[int, str]]] = defaultdict(list)
                other_weights: List[str] = []
                for k in sorted(shard_to_keys[shard_name]):
                    if k.endswith("_scale_inv") or k not in keys:
                        continue
                    m = exp_re.match(k)
                    if m:
                        il, eid, proj = int(m.group(1)), int(m.group(2)), m.group(3)
                        exp_groups[(il, proj)].append((eid, k))
                    else:
                        other_weights.append(k)

                # Pack grouped routed experts streaming 16 experts at a time
                for (il, proj), items in sorted(exp_groups.items()):
                    items.sort(key=lambda x: x[0])
                    n_e = len(items)
                    sample_t = sf.get_tensor(items[0][1])
                    N, K = sample_t.shape
                    del sample_t
                    target_dtype = choose_expert_dtype(il, proj, 40, args.expert_policy)
                    flags = TFLAG_EXPERT_STACKED | TFLAG_GPU_RESIDENT
                    if args.wht_block > 0:
                        flags |= TFLAG_HADAMARD_K

                    d_stride = N * (K // 4)
                    a_stride = N * (K // 8) if target_dtype == DTYPE_HQ3_G32 else 0
                    s_stride = N * (K // 32) * 2
                    canon = f"L{il:02d}.moe.routed.{proj}"
                    if n_e != 256:
                        canon += f".part_{items[0][0]}_{items[-1][0]}"

                    rec = writer.add_tensor_streaming_start(
                        name=canon,
                        dtype=target_dtype,
                        flags=flags,
                        layer_id=il,
                        wht_block=args.wht_block,
                        group_size=32,
                        shape=(n_e, N, K),
                        tensor_scale=1.0,
                        data_len=n_e * d_stride,
                        aux_len=n_e * a_stride,
                        scale_len=n_e * s_stride,
                    )

                    # Stream 16 experts at a time
                    for i0 in range(0, n_e, 16):
                        chunk = items[i0 : i0 + 16]
                        mats = []
                        for _, k_w in chunk:
                            w_raw = sf.get_tensor(k_w)
                            k_s = k_w + "_scale_inv"
                            s_inv = sf.get_tensor(k_s) if k_s in keys else None
                            mats.append(dequant_fp8_block_weight(w_raw, s_inv))
                        batch = torch.stack(mats, dim=0).to(device=device, dtype=torch.float32)
                        del mats

                        # Real Official FP8 Hadamard SQNR Ablation on first expert group of both HQ2 & HQ3!
                        if args.ablate_wht and i0 == 0 and len(ablation_stats) < 12:
                            w_sub = batch[:8]
                            for dt_test, dname in [(DTYPE_HQ2_G32, "HQ2_G32"), (DTYPE_HQ3_G32, "HQ3_G32")]:
                                for wb in (0, 32, 64):
                                    wr = wht_rotate_k(w_sub, wb)
                                    if dt_test == DTYPE_HQ2_G32:
                                        db, sb, ts = quantize_hq2_g32(wr)
                                        rr = dequantize_hq2_g32(db, sb, ts, w_sub.shape, device)
                                    else:
                                        lb, hb, sb, ts = quantize_hq3_g32(wr)
                                        rr = dequantize_hq3_g32(lb, hb, sb, ts, w_sub.shape, device)
                                    ro = wht_rotate_k(rr, wb)
                                    sqnr, cos, mx = compute_sqnr_cos(w_sub, ro)
                                    ablation_stats.append((f"{canon} ({dname})", f"WHT-{wb}" if wb else "Unrot", sqnr, cos, mx))

                        b_rot = wht_rotate_k(batch, args.wht_block)
                        if target_dtype == DTYPE_HQ2_G32:
                            d_b, s_b, _ = quantize_hq2_g32(b_rot, fixed_tensor_scale=1.0)
                            writer.write_at(rec["data_offset"] + i0 * d_stride, d_b)
                            writer.write_at(rec["scale_offset"] + i0 * s_stride, s_b)
                        else:
                            lo_b, hi_b, s_b, _ = quantize_hq3_g32(b_rot, fixed_tensor_scale=1.0)
                            writer.write_at(rec["data_offset"] + i0 * d_stride, lo_b)
                            writer.write_at(rec["aux_offset"] + i0 * a_stride, hi_b)
                            writer.write_at(rec["scale_offset"] + i0 * s_stride, s_b)
                        del batch, b_rot
                    quantized_count += 1

                # Pack any non-expert dense/norm tensors in this shard
                for k_w in other_weights:
                    w_raw = sf.get_tensor(k_w)
                    k_s = k_w + "_scale_inv"
                    s_inv = sf.get_tensor(k_s) if k_s in keys else None
                    w_f32 = dequant_fp8_block_weight(w_raw, s_inv)
                    if w_f32.ndim == 2 and w_f32.shape[-1] % 16 == 0 and w_f32.numel() >= 256 * 256:
                        d_b, s_b, t_s = quantize_nvfp4(w_f32.to(device))
                        writer.add_tensor(k_w[:127], DTYPE_NVFP4, TFLAG_GPU_RESIDENT, -1, 0, 16, tuple(w_f32.shape), t_s, d_b, b"", s_b)
                    else:
                        raw = np.ascontiguousarray(w_f32.numpy(), dtype=np.float32).tobytes()
                        writer.add_tensor(k_w[:127], DTYPE_F32, TFLAG_GPU_RESIDENT, -1, 0, 0, tuple(w_f32.shape), 1.0, raw)
                    quantized_count += 1
                    del w_raw, w_f32
        finally:
            # CRITICAL: Delete temp shard IMMEDIATELY to protect WSL2 disk & RAM!
            if tmp_shard.exists():
                tmp_shard.unlink()
                print(f"    Deleted temp shard {tmp_shard.name}")
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        q_sec = time.time() - tq0
        rss, hwm = get_host_ram_mib()
        stat = {
            "shard": shard_name,
            "download_bytes": dl_bytes,
            "download_sec": round(dl_sec, 2),
            "download_mbps": round(dl_mbps, 2),
            "quant_sec": round(q_sec, 2),
            "tensors_packed": quantized_count,
            "host_vmhwm_mib": round(hwm, 1),
        }
        manifest["completed_shards"].append(shard_name)
        manifest["shard_stats"].append(stat)
        with open(manifest_path, "w") as mf:
            json.dump(manifest, mf, indent=2)
        print(
            f"    Quantized {quantized_count} grouped tensor(s) in {q_sec:.2f}s | "
            f"Host VmRSS={rss:.0f} MiB, VmHWM={hwm:.0f} MiB"
        )

    total_bytes, sha = writer.finalize(write_sha256=True)
    rss, hwm = get_host_ram_mib()
    n_text_all = len(set(v for k, v in wm.items() if not k.startswith(("model.visual.", "mtp.")) and "ngram_embedding" not in k))
    print(f"\n[DONE] Mode 2 Official Streaming Output: {args.out}")
    print(f"  Shards processed : {len(text_shards)} / {n_text_all} text shards")
    print(f"  Output size      : {total_bytes / (1024**2):.2f} MiB | GPU arena={writer.gpu_arena_bytes/(1024**2):.2f} MiB")
    print(f"  Manifest         : {manifest_path}")
    print(f"  SHA-256          : {sha}")
    print(f"  Elapsed          : {time.time() - t_all:.2f}s | Peak Host VmHWM={hwm:.1f} MiB")
    if manifest["shard_stats"]:
        avg_s = sum(x["download_sec"] + x["quant_sec"] for x in manifest["shard_stats"]) / len(manifest["shard_stats"])
        print(f"  Estimated full {n_text_all}-shard pack ETA: {avg_s * n_text_all / 60.0:.1f} min ({avg_s:.1f} s/shard)")

    if ablation_stats:
        print("\n=== Official FP8 Hadamard Rotation Ablation (Un-Corrupted Official Weights) ===")
        print(f"  {'Tensor':36s} {'Rot':8s} {'SQNR (dB)':>10s} {'Cosine':>10s} {'MaxAbs':>10s}")
        for name, rot, sqnr, cos, mx in ablation_stats:
            print(f"  {name:36s} {rot:8s} {sqnr:10.3f} {cos:10.6f} {mx:10.6f}")


# =============================================================================
# Optional `.engram4k` Sidecar Header Packer (4 KiB Page-Aligned for io_uring O_DIRECT)
# =============================================================================
def pack_engram_sidecar(args: argparse.Namespace) -> None:
    """Create a 4 KiB-aligned `.engram4k` sidecar (or smoke sample with --engram-max-rows)."""
    from safetensors import safe_open

    src = args.pack_engram
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    max_rows = args.engram_max_rows

    with safe_open(src, framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
        # Prefer the largest 2D embedding weight table (skip tiny 16x128 head_bias/scale tensors)
        best_k = max(keys, key=lambda k: math.prod(sf.get_slice(k).get_shape()))
        sl = sf.get_slice(best_k)
        shape = sl.get_shape()
        dtype_str = str(sl.get_dtype())
        total_rows = int(shape[0])
        dim = int(shape[1]) if len(shape) > 1 else 128
        use_rows = min(total_rows, max_rows) if max_rows > 0 else total_rows

        print(f"[pack_engram] Source={src}, key={best_k}, shape={shape}, dtype={dtype_str}, writing {use_rows} rows -> {out}")
        row_bytes = dim * 2  # BF16
        data_bytes = align_up(use_rows * row_bytes, Q4SM120_ALIGNMENT)

        hdr = struct.pack(
            "<8s6I4Q",
            Q4SM120_ENGRAM_MAGIC,
            1,
            Q4SM120_HEADER_BYTES,
            16,
            dim,
            DTYPE_BF16,
            row_bytes,
            use_rows,
            use_rows // 16,
            Q4SM120_HEADER_BYTES,
            data_bytes,
        )
        assert len(hdr) == 64
        hdr += b"\x00" * (Q4SM120_HEADER_BYTES - 64)

        with open(out, "wb") as fp:
            fp.write(hdr)
            chunk = 65536
            written = 0
            for r0 in range(0, use_rows, chunk):
                r1 = min(use_rows, r0 + chunk)
                t = sl[r0:r1].to(torch.bfloat16)
                raw = t.view(torch.uint16).numpy().tobytes()
                fp.write(raw)
                written += len(raw)
            if data_bytes > written:
                fp.write(b"\x00" * (data_bytes - written))

    print(f"[pack_engram] Wrote {out} ({(Q4SM120_HEADER_BYTES + data_bytes)/(1024**2):.2f} MiB, 4 KiB-aligned)")


# =============================================================================
# Built-in Contract & Integrity Verifier (`--verify`)
# =============================================================================
def verify_q4sm120(path: str) -> None:
    p = Path(path)
    actual_size = p.stat().st_size
    with open(p, "rb") as f:
        hdr_raw = f.read(Q4SM120_HEADER_BYTES)
        assert len(hdr_raw) == Q4SM120_HEADER_BYTES
        fields = struct.unpack("<8s4I4Q20I3fI", hdr_raw[:152])
        magic, ver, hdr_b, n_tensors, ent_b = fields[0:5]
        table_off, data_off, total_b, gpu_arena_b = fields[5:9]
        num_layers = fields[9]
        wht_block = fields[28]
        source_kind = fields[32]

        assert magic == Q4SM120_MAGIC, f"Bad magic: {magic!r}"
        assert ver == Q4SM120_VERSION, f"Bad version: {ver}"
        assert hdr_b == Q4SM120_HEADER_BYTES
        assert ent_b == Q4SM120_ENTRY_BYTES
        assert table_off == Q4SM120_HEADER_BYTES
        assert data_off % Q4SM120_ALIGNMENT == 0
        assert total_b == actual_size, f"Header total_file_bytes={total_b} != disk={actual_size}"

        f.seek(table_off)
        raw_table = f.read(n_tensors * Q4SM120_ENTRY_BYTES)
        ranges: List[Tuple[int, int, str]] = []
        dtype_counts: Dict[str, int] = defaultdict(int)
        dtype_bytes: Dict[str, int] = defaultdict(int)
        calc_gpu_bytes = 0
        nan_checks = 0

        for i in range(n_tensors):
            raw_e = raw_table[i * Q4SM120_ENTRY_BYTES : (i + 1) * Q4SM120_ENTRY_BYTES]
            u = struct.unpack("<128s2Ii3I4IfI6Q", raw_e[:224])
            name = u[0].split(b"\x00", 1)[0].decode("utf-8")
            dtype, flags, layer_id, wb, gs, ndim = u[1:7]
            shape = u[7:11][:ndim]
            t_scale = u[11]
            d_off, d_len, a_off, a_len, s_off, s_len = u[13:19]

            assert math.isfinite(t_scale) and t_scale > 0.0, f"{name}: invalid tensor_scale={t_scale}"
            for label, off, ln in [("data", d_off, d_len), ("aux", a_off, a_len), ("scale", s_off, s_len)]:
                if ln > 0:
                    assert off % Q4SM120_ALIGNMENT == 0, f"{name}.{label} offset {off} not 4096-aligned"
                    assert off >= data_off and off + ln <= actual_size, f"{name}.{label} out of bounds"
                    ranges.append((off, off + align_up(ln), f"{name}.{label}"))

            aligned_sz = (
                (align_up(d_len) if d_len else 0)
                + (align_up(a_len) if a_len else 0)
                + (align_up(s_len) if s_len else 0)
            )
            if flags & TFLAG_GPU_RESIDENT:
                calc_gpu_bytes += aligned_sz
            dname = DTYPE_NAMES.get(dtype, str(dtype))
            dtype_counts[dname] += 1
            dtype_bytes[dname] += d_len + a_len + s_len

            # Spot-check NaN/Inf on all F32/BF16 tensors & HQ2/HQ3 scales
            if dtype == DTYPE_F32 and d_len > 0:
                f.seek(d_off)
                arr = np.frombuffer(f.read(d_len), dtype=np.float32)
                assert np.isfinite(arr).all(), f"{name}: NaN/Inf in F32 payload"
                nan_checks += 1
            elif dtype in (DTYPE_HQ2_G32, DTYPE_HQ3_G32) and s_len > 0:
                f.seek(s_off)
                sc = np.frombuffer(f.read(min(s_len, 4 * 1024 * 1024)), dtype=np.float16)
                assert np.isfinite(sc).all(), f"{name}: NaN/Inf in fp16 scales"
                nan_checks += 1
            elif dtype == DTYPE_NVFP4 and s_len > 0:
                f.seek(s_off)
                sc = np.frombuffer(f.read(min(s_len, 4 * 1024 * 1024)), dtype=np.uint8)
                assert not ((sc == 0x7F).any() or (sc == 0xFF).any()), f"{name}: NaN in UE4M3 scales"
                nan_checks += 1

        # Verify zero overlapping payload ranges
        ranges.sort(key=lambda x: x[0])
        for i in range(1, len(ranges)):
            assert ranges[i - 1][1] <= ranges[i][0], f"Overlap: {ranges[i-1]} vs {ranges[i]}"
        assert calc_gpu_bytes == gpu_arena_b, f"gpu_arena_bytes mismatch: hdr={gpu_arena_b} vs calc={calc_gpu_bytes}"

    print(f"[VERIFY PASS] {path}")
    print(f"  Magic/Version : Q4SM120 v{ver} | num_layers={num_layers} | default_wht_block={wht_block} | source_kind={source_kind}")
    print(f"  Tensors       : {n_tensors} (all {len(ranges)} payload planes 4096 B aligned, 0 overlaps, {nan_checks} NaN/Inf checks passed)")
    print(f"  File size     : {actual_size / (1024**3):.3f} GiB ({actual_size:,} B)")
    print(f"  GPU arena     : {gpu_arena_b / (1024**3):.3f} GiB ({gpu_arena_b:,} B)")
    print("  Dtype breakdown:")
    for k in sorted(dtype_counts.keys()):
        print(f"    {k:10s}: {dtype_counts[k]:4d} tensors | {dtype_bytes[k]/(1024**2):8.2f} MiB raw payload")


def main() -> None:
    ap = argparse.ArgumentParser(description="Streaming Hadamard Quantizer & Packer for .q4sm120 v1")
    ap.add_argument("--source", type=str, default="", help="gguf:<path>, ms:<repo>, or hf:<repo>")
    ap.add_argument("--out", type=str, default="", help="Output .q4sm120 or .engram4k path")
    ap.add_argument("--layers", type=str, default="0-3", help="Layer range for GGUF mode, e.g. 0-3 or 0-39")
    ap.add_argument("--wht-block", type=int, default=64, choices=[0, 32, 64], help="Orthonormal WHT block size on K")
    ap.add_argument("--expert-policy", type=str, default="mixed", choices=["mixed", "hq2", "hq3"])
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ablate-wht", action="store_true", help="Measure WHT-64 vs WHT-32 vs Unrotated SQNR/Cosine")
    ap.add_argument("--work-dir", type=str, default="/var/tmp/q4sm120_work", help="Disk-backed ext4 temp shard dir for Mode 2 (avoids /tmp tmpfs RAM)")
    ap.add_argument("--gpu-lock", type=str, default="/tmp/gpu_5060ti.lock", help="flock path acquired ONLY during GPU quant bursts (never during downloads)")
    ap.add_argument("--max-shards", type=int, default=0, help="Max shards to stream in Mode 2 (0 = all 23 text shards -> full canonical 40L pack)")
    ap.add_argument("--shard-filter", type=str, default="", help="Substring filter for Mode 2 shard selection")
    ap.add_argument("--include-engram", action="store_true", help="Include ngram_embedding shards in Mode 2")
    ap.add_argument("--resume", action="store_true", help="Resume Mode 2 from manifest JSON")
    ap.add_argument("--verify", type=str, default="", help="Verify an existing .q4sm120 file")
    ap.add_argument("--pack-engram", type=str, default="", help="Pack 4 KiB-aligned .engram4k from safetensors")
    ap.add_argument("--pack-engram-gguf", type=str, default="", help="Stream-pack lossless IQ4_NL .engram4k from local GGUF shard 2")
    ap.add_argument("--engram-max-rows", type=int, default=0, help="Limit rows when smoke-testing .engram4k")
    args = ap.parse_args()

    if args.verify:
        verify_q4sm120(args.verify)
        return
    if args.pack_engram_gguf:
        assert args.out, "--out required for --pack-engram-gguf"
        pack_engram_from_gguf(args)
        return
    if args.pack_engram:
        assert args.out, "--out required for --pack-engram"
        pack_engram_sidecar(args)
        return
    assert args.source and args.out, "Specify --source and --out (or --verify / --pack-engram)"

    if args.source.startswith("gguf:"):
        pack_from_gguf(args)
    elif args.source.startswith(("ms:", "hf:")):
        pack_from_remote_shards(args)
    else:
        raise ValueError(f"Unsupported --source: {args.source}")


if __name__ == "__main__":
    main()
