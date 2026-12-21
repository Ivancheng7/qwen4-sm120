#!/usr/bin/env python3
"""
verify_q4sm120.py — 6-Layer Zero-Trust Deterministic Verifier Pyramid for `.q4sm120`

Independent Python 3.10+ (stdlib-first, optional numpy acceleration) verifier matching
`include/qwen4_sm120/q4sm120_format.h` v1 ABI byte-for-byte.

6 Modular Verification Layers:
  1. `contract`  Bit-level binary contract, 4096 B alignment, non-overlap, exact file size,
                 CRC32/SHA-256 checksums, bijective 4L/40L tensor-set completeness, zero NaN/Inf.
  2. `twin`      Cross-language Python <-> CUDA exact bitwise dequant twin (`max_abs == 0.0`)
                 for NVFP4, HQ2_G32, HQ3_G32 across 5 adversarial matrices + WHT involution,
                 Parseval energy, and cross-language dot invariance (wht_block=32 & 64).
  3. `sqnr`      Per-layer activation output SQNR & cosine (`Y_ref = X @ W^T` vs
                 `Y_q = WHT(X) @ dequant(W_q)^T`) with deterministic auto-promotion flags
                 (`PROMOTE_TO_HQ3` / `PROMOTE_TO_NVFP4`).
  4. `equiv`     Prefill(N) vs N*Decode(1) equivalence gate on logits & 30-layer GDN states
                 (`cos >= 0.9999`), pinpointing exact first divergent token or layer.
  5. `golden`    Golden Logits PPL, mean KL(P_ref || P_ours), Top-1/Top-5 token agreement,
                 and 40-layer Router Top-8 Overlap curve (first-divergent layer localization).
  6. `smoke`     Zero-temperature behavioral & anti-repetition gate (N-gram collapse detector
                 + Needle-in-a-Haystack / exact-answer verification).
  + `self-test`  End-to-end verification of all 6 layers (including live CUDA Layer 2 GPU run).
"""

from __future__ import annotations

import argparse
import array
import collections
import datetime as _dt
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as _np  # type: ignore
except ImportError:
    _np = None

# ---------------------------------------------------------------------------
# .q4sm120 v1 ABI Constants (Strictly Matching q4sm120_format.h)
# ---------------------------------------------------------------------------
Q4SM120_MAGIC = b"Q4SM120\x00"
Q4SM120_ENGRAM_MAGIC = b"Q4ENG4K\x00"
Q4SM120_VERSION = 1
Q4SM120_ALIGNMENT = 4096
Q4SM120_HEADER_BYTES = 4096
Q4SM120_ENTRY_BYTES = 256
Q4SM120_NAME_MAX = 128

DTYPE_F32 = 0
DTYPE_BF16 = 1
DTYPE_F16 = 2
DTYPE_NVFP4 = 3
DTYPE_HQ2_G32 = 4
DTYPE_HQ3_G32 = 5
DTYPE_FP8_E4M3 = 6
DTYPE_E8P_G64 = 7
DTYPE_IQ4_NL = 100

DTYPE_NAMES = {
    DTYPE_F32: "F32",
    DTYPE_BF16: "BF16",
    DTYPE_F16: "F16",
    DTYPE_NVFP4: "NVFP4",
    DTYPE_HQ2_G32: "HQ2_G32",
    DTYPE_HQ3_G32: "HQ3_G32",
    DTYPE_FP8_E4M3: "FP8_E4M3",
    DTYPE_E8P_G64: "E8P_G64",
    DTYPE_IQ4_NL: "IQ4_NL",
}

TFLAG_NONE = 0
TFLAG_HADAMARD_K = 1 << 0
TFLAG_EXPERT_STACKED = 1 << 1
TFLAG_HOST_ONLY = 1 << 2
TFLAG_GPU_RESIDENT = 1 << 3

# Exact packed struct formats (verified against alignas(64) offsets in q4sm120_format.h)
_HDR_FMT = "<8sIIIIQQQQ20I3fI"     # 152 bytes; padded to 4096
_ENTRY_FMT = "<128sIIiIII4IfI6Q"   # 224 bytes; padded to 256
_ENGRAM_FMT = "<8s6I4Q"            # 64 bytes; padded to 4096

assert struct.calcsize(_HDR_FMT) == 152
assert struct.calcsize(_ENTRY_FMT) == 224
assert struct.calcsize(_ENGRAM_FMT) == 64

_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

DEFAULT_LOCK_FILE = "/tmp/gpu_5060ti.lock"


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _align_up(n: int, align: int = Q4SM120_ALIGNMENT) -> int:
    return (n + align - 1) & ~(align - 1)


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _f16_bits_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _f32_to_f16_bits(x: float) -> int:
    val = max(-65504.0, min(65504.0, float(x)))
    return struct.unpack("<H", struct.pack("<e", val))[0]


def _decode_e4m3fn_byte(b: int) -> float:
    sign = (b >> 7) & 1
    exp = (b >> 3) & 0xF
    man = b & 0x7
    if exp == 0xF and man == 0x7:
        return float("nan")
    if exp == 0:
        val = float(man) / 512.0
    else:
        val = math.ldexp(float(8 + man), exp - 10)
    return -val if sign else val


def _encode_ue4m3_byte(val: float) -> int:
    """Encode positive scalar into nearest representable UE4M3 (0x00..0x7E, never NaN 0x7F)."""
    v = max(0.0, min(448.0, float(val)))
    best_b = 0
    best_err = float("inf")
    for b in range(0x7F):  # 0x00..0x7E (positive, non-NaN)
        err = abs(_decode_e4m3fn_byte(b) - v)
        if err < best_err:
            best_err = err
            best_b = b
    return best_b


_UE4M3_DECODE_LUT = tuple(_decode_e4m3fn_byte(i) for i in range(256))


def _encode_e2m1_nibble(v: float) -> int:
    sign = 8 if v < 0.0 else 0
    a = abs(v)
    best_m = 0
    best_err = float("inf")
    for m in range(8):
        err = abs(_E2M1_TABLE[m] - a)
        if err < best_err:
            best_err = err
            best_m = m
    return sign | best_m


# ---------------------------------------------------------------------------
# Binary Parser & Writer for `.q4sm120` and `.engram4k`
# ---------------------------------------------------------------------------
def parse_q4sm120_header(buf: bytes) -> Dict[str, Any]:
    if len(buf) < Q4SM120_HEADER_BYTES:
        raise ValueError(f"Header truncated: {len(buf)} < {Q4SM120_HEADER_BYTES}")
    vals = struct.unpack_from(_HDR_FMT, buf, 0)
    return {
        "magic": vals[0],
        "version": vals[1],
        "header_bytes": vals[2],
        "num_tensors": vals[3],
        "tensor_entry_bytes": vals[4],
        "table_offset": vals[5],
        "data_offset": vals[6],
        "total_file_bytes": vals[7],
        "gpu_arena_bytes": vals[8],
        "num_layers": vals[9],
        "hidden_size": vals[10],
        "num_experts": vals[11],
        "top_k": vals[12],
        "moe_intermediate": vals[13],
        "shared_intermediate": vals[14],
        "full_attn_interval": vals[15],
        "hc_count": vals[16],
        "hc_lowrank": vals[17],
        "qsa_hq": vals[18],
        "qsa_hkv": vals[19],
        "qsa_head_dim": vals[20],
        "gdn_hk": vals[21],
        "gdn_hv": vals[22],
        "gdn_head_dim": vals[23],
        "gdn_conv_k": vals[24],
        "ple_layer_id": vals[25],
        "ple_heads": vals[26],
        "vocab_size": vals[27],
        "default_wht_block": vals[28],
        "rms_norm_eps": vals[29],
        "rope_theta": vals[30],
        "partial_rotary_factor": vals[31],
        "source_kind": vals[32],
    }


def pack_q4sm120_header(h: Dict[str, Any]) -> bytes:
    body = struct.pack(
        _HDR_FMT,
        h.get("magic", Q4SM120_MAGIC),
        int(h.get("version", Q4SM120_VERSION)),
        int(h.get("header_bytes", Q4SM120_HEADER_BYTES)),
        int(h["num_tensors"]),
        int(h.get("tensor_entry_bytes", Q4SM120_ENTRY_BYTES)),
        int(h.get("table_offset", Q4SM120_HEADER_BYTES)),
        int(h["data_offset"]),
        int(h["total_file_bytes"]),
        int(h.get("gpu_arena_bytes", 0)),
        int(h.get("num_layers", 4)),
        int(h.get("hidden_size", 2048)),
        int(h.get("num_experts", 256)),
        int(h.get("top_k", 8)),
        int(h.get("moe_intermediate", 512)),
        int(h.get("shared_intermediate", 512)),
        int(h.get("full_attn_interval", 4)),
        int(h.get("hc_count", 4)),
        int(h.get("hc_lowrank", 256)),
        int(h.get("qsa_hq", 16)),
        int(h.get("qsa_hkv", 2)),
        int(h.get("qsa_head_dim", 256)),
        int(h.get("gdn_hk", 16)),
        int(h.get("gdn_hv", 32)),
        int(h.get("gdn_head_dim", 128)),
        int(h.get("gdn_conv_k", 4)),
        int(h.get("ple_layer_id", 1)),
        int(h.get("ple_heads", 16)),
        int(h.get("vocab_size", 248320)),
        int(h.get("default_wht_block", 64)),
        float(h.get("rms_norm_eps", 1e-6)),
        float(h.get("rope_theta", 1e7)),
        float(h.get("partial_rotary_factor", 0.25)),
        int(h.get("source_kind", 0)),
    )
    return body + b"\x00" * (Q4SM120_HEADER_BYTES - len(body))


def parse_q4sm120_entry(buf: bytes, offset: int = 0) -> Dict[str, Any]:
    vals = struct.unpack_from(_ENTRY_FMT, buf, offset)
    raw_name = vals[0].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    return {
        "name": raw_name,
        "dtype": vals[1],
        "dtype_name": DTYPE_NAMES.get(vals[1], f"UNKNOWN({vals[1]})"),
        "flags": vals[2],
        "layer_id": vals[3],
        "wht_block": vals[4],
        "group_size": vals[5],
        "ndim": vals[6],
        "shape": [vals[7], vals[8], vals[9], vals[10]],
        "tensor_scale": vals[11],
        "reserved0": vals[12],
        "data_offset": vals[13],
        "data_bytes": vals[14],
        "aux_offset": vals[15],
        "aux_bytes": vals[16],
        "scale_offset": vals[17],
        "scale_bytes": vals[18],
    }


def pack_q4sm120_entry(e: Dict[str, Any]) -> bytes:
    name_b = e["name"].encode("utf-8")[: Q4SM120_NAME_MAX - 1]
    name_b = name_b + b"\x00" * (Q4SM120_NAME_MAX - len(name_b))
    sh = list(e["shape"]) + [1, 1, 1, 1]
    body = struct.pack(
        _ENTRY_FMT,
        name_b,
        int(e["dtype"]),
        int(e.get("flags", 0)),
        int(e.get("layer_id", -1)),
        int(e.get("wht_block", 0)),
        int(e.get("group_size", 0)),
        int(e["ndim"]),
        int(sh[0]), int(sh[1]), int(sh[2]), int(sh[3]),
        float(e.get("tensor_scale", 1.0)),
        0,
        int(e.get("data_offset", 0)),
        int(e.get("data_bytes", 0)),
        int(e.get("aux_offset", 0)),
        int(e.get("aux_bytes", 0)),
        int(e.get("scale_offset", 0)),
        int(e.get("scale_bytes", 0)),
    )
    return body + b"\x00" * (Q4SM120_ENTRY_BYTES - len(body))


def expected_plane_bytes(dtype: int, ndim: int, shape: Sequence[int]) -> Tuple[int, int, int]:
    """Return exact (data_bytes, aux_bytes, scale_bytes) per q4sm120_format.h."""
    if ndim == 3:
        rows = int(shape[0]) * int(shape[1])
        k = int(shape[2])
    elif ndim == 2:
        rows = int(shape[0])
        k = int(shape[1])
    elif ndim == 1:
        rows = 1
        k = int(shape[0])
    else:
        raise ValueError(f"Invalid ndim={ndim}")

    if dtype == DTYPE_F32:
        return rows * k * 4, 0, 0
    if dtype in (DTYPE_BF16, DTYPE_F16):
        return rows * k * 2, 0, 0
    if dtype == DTYPE_NVFP4:
        return rows * (k // 2), 0, rows * (k // 16)
    if dtype == DTYPE_HQ2_G32:
        return rows * (k // 4), 0, rows * (k // 32) * 2
    if dtype == DTYPE_HQ3_G32:
        return rows * (k // 4), rows * (k // 8), rows * (k // 32) * 2
    if dtype == DTYPE_FP8_E4M3:
        return rows * k, 0, rows * 4
    if dtype == DTYPE_E8P_G64:
        return rows * (k // 4), 0, rows * (k // 64)
    raise ValueError(f"Unsupported dtype={dtype}")


def expected_qwen4_canonical_tensors(hdr: Dict[str, Any], num_layers_override: Optional[int] = None) -> Dict[str, Tuple[int, Tuple[int, ...]]]:
    """Return canonical Qwen4-35B-A3B tensor map {name: (layer_id, shape_tuple)} matching q4sm120_format.h."""
    L = int(num_layers_override if num_layers_override is not None else hdr["num_layers"])
    H = int(hdr["hidden_size"])
    E = int(hdr["num_experts"])
    Im = int(hdr["moe_intermediate"])
    Is = int(hdr["shared_intermediate"])
    interval = max(1, int(hdr["full_attn_interval"]))
    hc_c = int(hdr["hc_count"])
    hc_r = int(hdr["hc_lowrank"])
    hc_dim = hc_c * H
    V = int(hdr["vocab_size"])
    qsa_hq = int(hdr["qsa_hq"])
    qsa_hkv = int(hdr["qsa_hkv"])
    qsa_d = int(hdr["qsa_head_dim"])
    gdn_hk = int(hdr["gdn_hk"])
    gdn_hv = int(hdr["gdn_hv"])
    gdn_d = int(hdr["gdn_head_dim"])
    gdn_conv = int(hdr["gdn_conv_k"])
    ple_il = int(hdr["ple_layer_id"])
    gdn_qk_dim = gdn_hk * gdn_d
    gdn_v_dim = gdn_hv * gdn_d
    gdn_qkv_dim = 2 * gdn_qk_dim + gdn_v_dim

    exp: Dict[str, Tuple[int, Tuple[int, ...]]] = {
        "embed_tokens.weight": (-1, (V, H)),
        "lm_head.weight": (-1, (V, H)),
        "output_hc.norm": (-1, (hc_dim,)),
        "output_hc.down": (-1, (hc_r, hc_dim)),
        "output_hc.up": (-1, (hc_dim, hc_r)),
    }

    for il in range(L):
        p = f"L{il:02d}"
        exp[f"{p}.hc_attn.norm"] = (il, (hc_dim,))
        exp[f"{p}.hc_attn.down_inject"] = (il, (hc_r + hc_c, hc_dim))
        exp[f"{p}.hc_attn.up"] = (il, (hc_dim, hc_r))
        exp[f"{p}.hc_ffn.norm"] = (il, (hc_dim,))
        exp[f"{p}.hc_ffn.down_inject"] = (il, (hc_r + hc_c, hc_dim))
        exp[f"{p}.hc_ffn.up"] = (il, (hc_dim, hc_r))

        if (il % interval) != (interval - 1):
            exp[f"{p}.gdn.in_proj_qkvz"] = (il, (gdn_qkv_dim + gdn_v_dim, H))
            exp[f"{p}.gdn.in_proj_ba"] = (il, (2 * gdn_hv, H))
            exp[f"{p}.gdn.conv1d"] = (il, (gdn_qkv_dim, gdn_conv))
            exp[f"{p}.gdn.ssm_a"] = (il, (gdn_hv,))
            exp[f"{p}.gdn.dt_bias"] = (il, (gdn_hv,))
            exp[f"{p}.gdn.norm"] = (il, (gdn_d,))
            exp[f"{p}.gdn.out_proj"] = (il, (H, gdn_v_dim))
        else:
            exp[f"{p}.qsa.q_proj"] = (il, (qsa_hq * qsa_d * 2, H))
            exp[f"{p}.qsa.k_proj"] = (il, (qsa_hkv * qsa_d, H))
            exp[f"{p}.qsa.v_proj"] = (il, (qsa_hkv * qsa_d, H))
            exp[f"{p}.qsa.o_proj"] = (il, (H, qsa_hq * qsa_d))
            exp[f"{p}.qsa.q_norm"] = (il, (qsa_d,))
            exp[f"{p}.qsa.k_norm"] = (il, (qsa_d,))
            exp[f"{p}.qsa.indexer_q_proj"] = (il, (512, H))
            exp[f"{p}.qsa.indexer_k_proj"] = (il, (128, H))
            exp[f"{p}.qsa.indexer_q_norm"] = (il, (128,))
            exp[f"{p}.qsa.indexer_k_norm"] = (il, (128,))

        if il == ple_il:
            exp[f"{p}.ple.key_proj"] = (il, (hc_dim, H))
            exp[f"{p}.ple.value_proj"] = (il, (H, H))
            exp[f"{p}.ple.conv1d"] = (il, (hc_dim, gdn_conv))
            exp[f"{p}.ple.norm_conv"] = (il, (hc_dim,))
            exp[f"{p}.ple.norm_key"] = (il, (hc_dim,))
            exp[f"{p}.ple.norm_query"] = (il, (hc_dim,))

        exp[f"{p}.moe.router"] = (il, (E, H))
        exp[f"{p}.moe.shared_gate_inp"] = (il, (H,))
        exp[f"{p}.moe.shared.gate"] = (il, (Is, H))
        exp[f"{p}.moe.shared.up"] = (il, (Is, H))
        exp[f"{p}.moe.shared.down"] = (il, (H, Is))
        exp[f"{p}.moe.routed.gate"] = (il, (E, Im, H))
        exp[f"{p}.moe.routed.up"] = (il, (E, Im, H))
        exp[f"{p}.moe.routed.down"] = (il, (E, H, Im))

    return exp


# ---------------------------------------------------------------------------
# Layer 1: Bit-Level Binary Contract & Completeness Gate (`contract`)
# ---------------------------------------------------------------------------
def _scan_nonfinite_plane(f, offset: int, nbytes: int, kind: str) -> int:
    """Chunked streaming scan (4 MiB) for NaN/Inf in F32/BF16/F16/UE4M3 planes."""
    if nbytes == 0:
        return 0
    f.seek(offset)
    bad = 0
    rem = nbytes
    chunk_sz = 4 * 1024 * 1024
    while rem > 0:
        take = min(rem, chunk_sz)
        # Keep alignment to element size
        elem = 4 if kind == "f32" else (2 if kind in ("bf16", "f16") else 1)
        take = (take // elem) * elem
        buf = f.read(take)
        if len(buf) != take:
            return bad + 1
        rem -= take
        if _np is not None:
            if kind == "f32":
                arr = _np.frombuffer(buf, dtype="<f4")
                bad += int(_np.count_nonzero(~_np.isfinite(arr)))
            elif kind == "f16":
                arr = _np.frombuffer(buf, dtype="<u2")
                bad += int(_np.count_nonzero((arr & 0x7C00) == 0x7C00))
            elif kind == "bf16":
                arr = _np.frombuffer(buf, dtype="<u2")
                bad += int(_np.count_nonzero((arr & 0x7F80) == 0x7F80))
            elif kind == "ue4m3":
                arr = _np.frombuffer(buf, dtype=_np.uint8)
                bad += int(_np.count_nonzero((arr & 0x7F) == 0x7F))
        else:
            if kind == "f32":
                arr = array.array("f")
                arr.frombytes(buf)
                bad += sum(1 for v in arr if not math.isfinite(v))
            elif kind == "f16":
                arr = array.array("H")
                arr.frombytes(buf)
                bad += sum(1 for u in arr if (u & 0x7C00) == 0x7C00)
            elif kind == "bf16":
                arr = array.array("H")
                arr.frombytes(buf)
                bad += sum(1 for u in arr if (u & 0x7F80) == 0x7F80)
            elif kind == "ue4m3":
                bad += sum(1 for b in buf if (b & 0x7F) == 0x7F)
    return bad


def _stream_file_checksums(path: Path) -> Tuple[str, str]:
    crc = 0
    sha = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            crc = zlib.crc32(chunk, crc)
            sha.update(chunk)
    return f"{crc & 0xFFFFFFFF:08x}", sha.hexdigest()


def verify_engram4k(engram_path: Path) -> Dict[str, Any]:
    errors: List[str] = []
    if not engram_path.is_file():
        return {"pass": False, "errors": [f"Engram file missing: {engram_path}"]}
    file_size = engram_path.stat().st_size
    if file_size < Q4SM120_HEADER_BYTES:
        return {"pass": False, "errors": [f"Engram file too small: {file_size} B"]}
    with engram_path.open("rb") as f:
        vals = struct.unpack_from(_ENGRAM_FMT, f.read(Q4SM120_HEADER_BYTES), 0)
    magic, version, hdr_bytes, num_heads, head_dim, dtype, row_bytes, num_rows, rows_per_head, data_off, data_bytes = vals
    if magic != Q4SM120_ENGRAM_MAGIC:
        errors.append(f"Bad engram magic: {magic!r}")
    if version != Q4SM120_VERSION:
        errors.append(f"Bad engram version: {version}")
    if hdr_bytes != Q4SM120_HEADER_BYTES:
        errors.append(f"Bad engram header_bytes: {hdr_bytes}")
    if data_off != Q4SM120_HEADER_BYTES or (data_off % Q4SM120_ALIGNMENT) != 0:
        errors.append(f"Misaligned engram data_offset: {data_off}")
    if (data_bytes % Q4SM120_ALIGNMENT) != 0:
        errors.append(f"Engram data_bytes not 4096 B padded: {data_bytes}")
    if data_off + data_bytes != file_size:
        errors.append(f"Engram file size mismatch: actual={file_size}, header={data_off + data_bytes}")
    if num_rows * row_bytes > data_bytes:
        errors.append(f"Engram payload overflow: num_rows*row_bytes={num_rows * row_bytes} > data_bytes={data_bytes}")
    return {
        "pass": len(errors) == 0,
        "path": str(engram_path),
        "file_bytes": file_size,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "dtype": DTYPE_NAMES.get(dtype, str(dtype)),
        "row_bytes": row_bytes,
        "num_rows": num_rows,
        "errors": errors,
    }


def run_layer1_contract(
    file_path: Path,
    expect_layers: str = "auto",
    engram_path: Optional[Path] = None,
    expected_crc32: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    skip_checksums: bool = False,
    skip_nan_scan: bool = False,
) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    if not file_path.is_file():
        return {"layer": 1, "name": "contract", "pass": False, "errors": [f"File not found: {file_path}"]}

    actual_size = file_path.stat().st_size
    if actual_size < Q4SM120_HEADER_BYTES:
        return {"layer": 1, "name": "contract", "pass": False, "errors": [f"File smaller than 4096 B header: {actual_size}"]}

    with file_path.open("rb") as f:
        hdr = parse_q4sm120_header(f.read(Q4SM120_HEADER_BYTES))
        if hdr["magic"] != Q4SM120_MAGIC:
            errors.append(f"Invalid magic: {hdr['magic']!r} != {Q4SM120_MAGIC!r}")
        if hdr["version"] != Q4SM120_VERSION:
            errors.append(f"Invalid version: {hdr['version']} != {Q4SM120_VERSION}")
        if hdr["header_bytes"] != Q4SM120_HEADER_BYTES:
            errors.append(f"Invalid header_bytes: {hdr['header_bytes']}")
        if hdr["tensor_entry_bytes"] != Q4SM120_ENTRY_BYTES:
            errors.append(f"Invalid tensor_entry_bytes: {hdr['tensor_entry_bytes']}")
        if hdr["table_offset"] != Q4SM120_HEADER_BYTES:
            errors.append(f"Invalid table_offset: {hdr['table_offset']}")
        if (hdr["data_offset"] % Q4SM120_ALIGNMENT) != 0:
            errors.append(f"data_offset not 4096-aligned: {hdr['data_offset']}")
        min_data_off = _align_up(hdr["table_offset"] + hdr["num_tensors"] * Q4SM120_ENTRY_BYTES)
        if hdr["data_offset"] < min_data_off:
            errors.append(f"data_offset {hdr['data_offset']} overlaps tensor table end {min_data_off}")
        if hdr["total_file_bytes"] != actual_size:
            errors.append(f"File size mismatch: os.stat={actual_size} vs header.total_file_bytes={hdr['total_file_bytes']}")

        f.seek(hdr["table_offset"])
        tbl_bytes = f.read(hdr["num_tensors"] * Q4SM120_ENTRY_BYTES)
        if len(tbl_bytes) != hdr["num_tensors"] * Q4SM120_ENTRY_BYTES:
            errors.append("Truncated tensor directory table")
            entries: List[Dict[str, Any]] = []
        else:
            entries = [parse_q4sm120_entry(tbl_bytes, i * Q4SM120_ENTRY_BYTES) for i in range(hdr["num_tensors"])]

        intervals: List[Tuple[int, int, str]] = []
        seen_names: Dict[str, Dict[str, Any]] = {}
        computed_gpu_arena = 0
        nan_inf_hits: List[Dict[str, Any]] = []

        for idx, e in enumerate(entries):
            name = e["name"]
            if not name:
                errors.append(f"Entry #{idx} has empty name")
                continue
            if name in seen_names:
                errors.append(f"Duplicate tensor name: '{name}'")
            seen_names[name] = e

            if not math.isfinite(e["tensor_scale"]) or e["tensor_scale"] <= 0.0:
                errors.append(f"Tensor '{name}' invalid tensor_scale={e['tensor_scale']}")

            if e["dtype"] not in DTYPE_NAMES:
                errors.append(f"Tensor '{name}' unknown dtype={e['dtype']}")
                continue

            # WHT flag consistency
            has_wht = bool(e["flags"] & TFLAG_HADAMARD_K)
            if has_wht and e["wht_block"] not in (32, 64):
                errors.append(f"Tensor '{name}' sets TFLAG_HADAMARD_K with invalid wht_block={e['wht_block']}")
            if (not has_wht) and e["wht_block"] != 0:
                errors.append(f"Tensor '{name}' has wht_block={e['wht_block']} without TFLAG_HADAMARD_K")

            # Group size consistency
            if e["dtype"] == DTYPE_NVFP4 and e["group_size"] != 16:
                errors.append(f"Tensor '{name}' NVFP4 group_size={e['group_size']} != 16")
            if e["dtype"] in (DTYPE_HQ2_G32, DTYPE_HQ3_G32) and e["group_size"] != 32:
                errors.append(f"Tensor '{name}' {e['dtype_name']} group_size={e['group_size']} != 32")
            if e["dtype"] == DTYPE_E8P_G64 and e["group_size"] != 64:
                errors.append(f"Tensor '{name}' E8P_G64 group_size={e['group_size']} != 64")

            # Exact plane byte size checks
            try:
                exp_d, exp_a, exp_s = expected_plane_bytes(e["dtype"], e["ndim"], e["shape"])
                if e["data_bytes"] != exp_d:
                    errors.append(f"Tensor '{name}' data_bytes={e['data_bytes']} != expected {exp_d}")
                if e["aux_bytes"] != exp_a:
                    errors.append(f"Tensor '{name}' aux_bytes={e['aux_bytes']} != expected {exp_a}")
                if e["scale_bytes"] != exp_s:
                    errors.append(f"Tensor '{name}' scale_bytes={e['scale_bytes']} != expected {exp_s}")
            except ValueError as exc:
                errors.append(f"Tensor '{name}' size check error: {exc}")

            # 4096 B alignment & range tracking
            aligned_sum = 0
            for pname, off_k, sz_k in [
                ("data", "data_offset", "data_bytes"),
                ("aux", "aux_offset", "aux_bytes"),
                ("scale", "scale_offset", "scale_bytes"),
            ]:
                off = e[off_k]
                sz = e[sz_k]
                if sz == 0:
                    continue
                if (off % Q4SM120_ALIGNMENT) != 0:
                    errors.append(f"Tensor '{name}'.{pname} offset {off} not 4096-aligned")
                end_aligned = off + _align_up(sz)
                if off < hdr["data_offset"] or (off + sz) > actual_size:
                    errors.append(f"Tensor '{name}'.{pname} [{off}, {off + sz}) out of payload bounds [{hdr['data_offset']}, {actual_size})")
                intervals.append((off, end_aligned, f"{name}.{pname}"))
                aligned_sum += _align_up(sz)

            if e["flags"] & TFLAG_GPU_RESIDENT:
                computed_gpu_arena += aligned_sum

            # NaN/Inf scan on F32/BF16/F16 & all scale planes
            if not skip_nan_scan and len(errors) < 200:
                if e["dtype"] == DTYPE_F32:
                    c = _scan_nonfinite_plane(f, e["data_offset"], e["data_bytes"], "f32")
                    if c:
                        nan_inf_hits.append({"tensor": name, "plane": "data(f32)", "count": c})
                elif e["dtype"] == DTYPE_BF16:
                    c = _scan_nonfinite_plane(f, e["data_offset"], e["data_bytes"], "bf16")
                    if c:
                        nan_inf_hits.append({"tensor": name, "plane": "data(bf16)", "count": c})
                elif e["dtype"] == DTYPE_F16:
                    c = _scan_nonfinite_plane(f, e["data_offset"], e["data_bytes"], "f16")
                    if c:
                        nan_inf_hits.append({"tensor": name, "plane": "data(f16)", "count": c})
                elif e["dtype"] in (DTYPE_NVFP4, DTYPE_E8P_G64) and e["scale_bytes"] > 0:
                    c = _scan_nonfinite_plane(f, e["scale_offset"], e["scale_bytes"], "ue4m3")
                    if c:
                        nan_inf_hits.append({"tensor": name, "plane": "scale(ue4m3)", "count": c})
                elif e["dtype"] in (DTYPE_HQ2_G32, DTYPE_HQ3_G32) and e["scale_bytes"] > 0:
                    c = _scan_nonfinite_plane(f, e["scale_offset"], e["scale_bytes"], "f16")
                    if c:
                        nan_inf_hits.append({"tensor": name, "plane": "scale(f16)", "count": c})
                elif e["dtype"] == DTYPE_FP8_E4M3 and e["scale_bytes"] > 0:
                    c = _scan_nonfinite_plane(f, e["scale_offset"], e["scale_bytes"], "f32")
                    if c:
                        nan_inf_hits.append({"tensor": name, "plane": "scale(f32)", "count": c})

        if nan_inf_hits:
            errors.append(f"Found NaN/Inf in {len(nan_inf_hits)} tensor plane(s): {nan_inf_hits[:5]}")

        # Overlap sweep
        intervals.sort(key=lambda x: (x[0], x[1]))
        overlaps = 0
        for i in range(1, len(intervals)):
            prev_s, prev_e, prev_n = intervals[i - 1]
            cur_s, cur_e, cur_n = intervals[i]
            if cur_s < prev_e:
                overlaps += 1
                if overlaps <= 10:
                    errors.append(f"Byte-range overlap: {prev_n} [{prev_s},{prev_e}) vs {cur_n} [{cur_s},{cur_e})")

        if hdr["gpu_arena_bytes"] != computed_gpu_arena:
            warnings.append(
                f"header.gpu_arena_bytes={hdr['gpu_arena_bytes']} vs sum(GPU_RESIDENT aligned)={computed_gpu_arena}"
            )

        # Bijective canonical tensor-set completeness check
        completeness: Dict[str, Any] = {"checked": False}
        if expect_layers != "none":
            l_target = hdr["num_layers"] if expect_layers == "auto" else int(expect_layers)
            exp_map = expected_qwen4_canonical_tensors(hdr, num_layers_override=l_target)
            actual_names = set(seen_names.keys())
            exp_names = set(exp_map.keys())
            missing = sorted(exp_names - actual_names)
            extra = sorted(actual_names - exp_names)
            shape_mismatches: List[str] = []
            for nm in sorted(exp_names & actual_names):
                exp_il, exp_sh = exp_map[nm]
                e = seen_names[nm]
                act_sh = tuple(e["shape"][: e["ndim"]])
                if e["layer_id"] != exp_il:
                    shape_mismatches.append(f"{nm}: layer_id={e['layer_id']} != {exp_il}")
                if act_sh != exp_sh:
                    shape_mismatches.append(f"{nm}: shape={act_sh} != {exp_sh}")
            completeness = {
                "checked": True,
                "expected_layers": l_target,
                "expected_count": len(exp_names),
                "actual_count": len(actual_names),
                "missing": missing[:20],
                "extra": extra[:20],
                "shape_mismatches": shape_mismatches[:20],
            }
            if missing:
                errors.append(f"Missing {len(missing)} canonical tensor(s): {missing[:5]}")
            if extra:
                errors.append(f"Unexpected {len(extra)} extra tensor(s): {extra[:5]}")
            if shape_mismatches:
                errors.append(f"{len(shape_mismatches)} shape/layer_id mismatch(es): {shape_mismatches[:5]}")

    # Checksums (sidecar .crc32 / .sha256 or explicit expected values)
    checksums: Dict[str, Any] = {"computed": False}
    if not skip_checksums:
        crc_hex, sha_hex = _stream_file_checksums(file_path)
        checksums = {"computed": True, "crc32": crc_hex, "sha256": sha_hex}
        crc_sidecar = Path(str(file_path) + ".crc32")
        sha_sidecar = Path(str(file_path) + ".sha256")
        exp_c = expected_crc32
        exp_s = expected_sha256
        if exp_c is None and crc_sidecar.is_file():
            exp_c = crc_sidecar.read_text(encoding="utf-8").strip().split()[0].lower()
        if exp_s is None and sha_sidecar.is_file():
            exp_s = sha_sidecar.read_text(encoding="utf-8").strip().split()[0].lower()
        if exp_c is not None:
            checksums["expected_crc32"] = exp_c.lower()
            if crc_hex != exp_c.lower():
                errors.append(f"CRC32 mismatch: actual={crc_hex} != expected={exp_c.lower()}")
        if exp_s is not None:
            checksums["expected_sha256"] = exp_s.lower()
            if sha_hex != exp_s.lower():
                errors.append(f"SHA-256 mismatch: actual={sha_hex} != expected={exp_s.lower()}")

    engram_res = verify_engram4k(engram_path) if engram_path else None
    if engram_res and not engram_res["pass"]:
        errors.extend(engram_res["errors"])

    return {
        "layer": 1,
        "name": "contract",
        "timestamp": _utc_now(),
        "path": str(file_path),
        "file_bytes": actual_size,
        "num_tensors": hdr["num_tensors"],
        "num_layers": hdr["num_layers"],
        "default_wht_block": hdr["default_wht_block"],
        "gpu_arena_bytes": hdr["gpu_arena_bytes"],
        "overlaps": overlaps,
        "nan_inf_hits": nan_inf_hits,
        "completeness": completeness,
        "checksums": checksums,
        "engram": engram_res,
        "warnings": warnings,
        "errors": errors,
        "pass": len(errors) == 0,
    }


# ---------------------------------------------------------------------------
# Reference Python Quantization, Bitwise Dequant & Orthonormal WHT
# ---------------------------------------------------------------------------
def py_wht_rows(mat: List[List[float]], block: int) -> List[List[float]]:
    """Orthonormal Walsh-Hadamard transform along K in contiguous blocks of `block` (32 or 64)."""
    if block not in (32, 64):
        raise ValueError(f"Unsupported wht_block={block}")
    scale = 1.0 / math.sqrt(float(block))
    out: List[List[float]] = []
    for row in mat:
        k = len(row)
        if k % block != 0:
            raise ValueError(f"K={k} not divisible by wht_block={block}")
        r_out = [0.0] * k
        for base in range(0, k, block):
            v = [float(x) for x in row[base : base + block]]
            step = 1
            while step < block:
                for i in range(0, block, step * 2):
                    for j in range(step):
                        a = v[i + j]
                        b = v[i + j + step]
                        v[i + j] = a + b
                        v[i + j + step] = a - b
                step <<= 1
            for j in range(block):
                r_out[base + j] = _f32(v[j] * scale)
        out.append(r_out)
    return out


def py_encode_nvfp4(mat: List[List[float]]) -> Tuple[bytes, bytes, float]:
    rows = len(mat)
    k = len(mat[0])
    max_abs = max((abs(x) for row in mat for x in row), default=0.0)
    # Keep per-block UE4M3 scales safely within representable [0, 448]
    tensor_scale = _f32(max_abs / (6.0 * 128.0)) if max_abs > 6.0 * 256.0 else _f32(1.0)
    if tensor_scale == 0.0:
        tensor_scale = _f32(1.0)
    data = bytearray(rows * (k // 2))
    scales = bytearray(rows * (k // 16))
    for r in range(rows):
        row = mat[r]
        for g in range(k // 16):
            blk = row[g * 16 : (g + 1) * 16]
            bmax = max(abs(x) for x in blk)
            s_raw = (bmax / (6.0 * tensor_scale)) if bmax > 0.0 else 0.0
            sb = _encode_ue4m3_byte(s_raw)
            if sb == 0 and bmax > 0.0:
                sb = 1
            scales[r * (k // 16) + g] = sb
            s_val = _UE4M3_DECODE_LUT[sb] * tensor_scale
            inv_s = (1.0 / s_val) if s_val > 0.0 else 0.0
            for j in range(0, 16, 2):
                n0 = _encode_e2m1_nibble(blk[j] * inv_s)
                n1 = _encode_e2m1_nibble(blk[j + 1] * inv_s)
                data[r * (k // 2) + g * 8 + (j >> 1)] = n0 | (n1 << 4)
    return bytes(data), bytes(scales), tensor_scale


def py_dequant_nvfp4(data: bytes, scales: bytes, rows: int, k: int, tensor_scale: float) -> List[float]:
    ts = _f32(tensor_scale)
    out = [0.0] * (rows * k)
    half_k = k // 2
    g_k = k // 16
    for r in range(rows):
        d_row = r * half_k
        s_row = r * g_k
        o_row = r * k
        for g in range(g_k):
            s = _f32(_UE4M3_DECODE_LUT[scales[s_row + g]])
            base_k = g * 16
            base_d = d_row + g * 8
            for j in range(8):
                pb = data[base_d + j]
                w0 = _E2M1_TABLE[pb & 0xF]
                w1 = _E2M1_TABLE[(pb >> 4) & 0xF]
                out[o_row + base_k + 2 * j] = _f32(_f32(w0 * s) * ts)
                out[o_row + base_k + 2 * j + 1] = _f32(_f32(w1 * s) * ts)
    return out


def py_encode_hq2_g32(mat: List[List[float]]) -> Tuple[bytes, bytes, float]:
    rows = len(mat)
    k = len(mat[0])
    max_abs = max((abs(x) for row in mat for x in row), default=0.0)
    tensor_scale = _f32(max_abs / 30000.0) if max_abs > 30000.0 else _f32(1.0)
    data = bytearray(rows * (k // 4))
    scales = bytearray(rows * (k // 32) * 2)
    for r in range(rows):
        row = mat[r]
        for g in range(k // 32):
            blk = row[g * 32 : (g + 1) * 32]
            bmax = max(abs(x) for x in blk)
            s_raw = (bmax / (1.5 * tensor_scale)) if bmax > 0.0 else 0.0
            sh = _f32_to_f16_bits(s_raw)
            struct.pack_into("<H", scales, (r * (k // 32) + g) * 2, sh)
            s_val = _f16_bits_to_f32(sh) * tensor_scale
            inv_s = (1.0 / s_val) if s_val > 0.0 else 0.0
            for j in range(0, 32, 4):
                byte_v = 0
                for sub in range(4):
                    q = int(round(blk[j + sub] * inv_s + 1.5))
                    q = max(0, min(3, q))
                    byte_v |= q << (2 * sub)
                data[r * (k // 4) + g * 8 + (j >> 2)] = byte_v
    return bytes(data), bytes(scales), tensor_scale


def py_dequant_hq2_g32(data: bytes, scales: bytes, rows: int, k: int, tensor_scale: float) -> List[float]:
    ts = _f32(tensor_scale)
    out = [0.0] * (rows * k)
    q_k = k // 4
    g_k = k // 32
    for r in range(rows):
        for g in range(g_k):
            sh = struct.unpack_from("<H", scales, (r * g_k + g) * 2)[0]
            s = _f32(_f16_bits_to_f32(sh))
            for j in range(8):
                pb = data[r * q_k + g * 8 + j]
                base = r * k + g * 32 + j * 4
                for sub in range(4):
                    q = (pb >> (2 * sub)) & 3
                    out[base + sub] = _f32(_f32(_f32(float(q) - 1.5) * s) * ts)
    return out


def py_encode_hq3_g32(mat: List[List[float]]) -> Tuple[bytes, bytes, bytes, float]:
    rows = len(mat)
    k = len(mat[0])
    max_abs = max((abs(x) for row in mat for x in row), default=0.0)
    tensor_scale = _f32(max_abs / 30000.0) if max_abs > 30000.0 else _f32(1.0)
    data_lo = bytearray(rows * (k // 4))
    aux_hi = bytearray(rows * (k // 8))
    scales = bytearray(rows * (k // 32) * 2)
    for r in range(rows):
        row = mat[r]
        for g in range(k // 32):
            blk = row[g * 32 : (g + 1) * 32]
            bmax = max(abs(x) for x in blk)
            s_raw = (bmax / (3.5 * tensor_scale)) if bmax > 0.0 else 0.0
            sh = _f32_to_f16_bits(s_raw)
            struct.pack_into("<H", scales, (r * (k // 32) + g) * 2, sh)
            s_val = _f16_bits_to_f32(sh) * tensor_scale
            inv_s = (1.0 / s_val) if s_val > 0.0 else 0.0
            qs = [max(0, min(7, int(round(x * inv_s + 3.5)))) for x in blk]
            for j in range(0, 32, 4):
                lo_b = 0
                for sub in range(4):
                    lo_b |= (qs[j + sub] & 3) << (2 * sub)
                data_lo[r * (k // 4) + g * 8 + (j >> 2)] = lo_b
            for j in range(0, 32, 8):
                hi_b = 0
                for sub in range(8):
                    hi_b |= ((qs[j + sub] >> 2) & 1) << sub
                aux_hi[r * (k // 8) + g * 4 + (j >> 3)] = hi_b
    return bytes(data_lo), bytes(aux_hi), bytes(scales), tensor_scale


def py_dequant_hq3_g32(data_lo: bytes, aux_hi: bytes, scales: bytes, rows: int, k: int, tensor_scale: float) -> List[float]:
    ts = _f32(tensor_scale)
    out = [0.0] * (rows * k)
    lo_k = k // 4
    hi_k = k // 8
    g_k = k // 32
    for r in range(rows):
        for g in range(g_k):
            sh = struct.unpack_from("<H", scales, (r * g_k + g) * 2)[0]
            s = _f32(_f16_bits_to_f32(sh))
            for k_sub in range(32):
                kk = g * 32 + k_sub
                lo_b = data_lo[r * lo_k + (kk >> 2)]
                hi_b = aux_hi[r * hi_k + (kk >> 3)]
                q = ((lo_b >> (2 * (kk & 3))) & 3) | (((hi_b >> (kk & 7)) & 1) << 2)
                out[r * k + kk] = _f32(_f32(_f32(float(q) - 3.5) * s) * ts)
    return out


def write_mini_q4sm120(path: Path, tensors: List[Dict[str, Any]], hdr_overrides: Optional[Dict[str, Any]] = None) -> None:
    """Write a strictly 4096 B-aligned .q4sm120 file from tensor specs."""
    data_start = _align_up(Q4SM120_HEADER_BYTES + len(tensors) * Q4SM120_ENTRY_BYTES)
    cursor = data_start
    entries: List[Dict[str, Any]] = []
    blobs: List[Tuple[int, bytes]] = []
    gpu_arena = 0

    for t in tensors:
        d_b = t.get("data", b"")
        a_b = t.get("aux", b"")
        s_b = t.get("scale", b"")
        d_off = cursor if d_b else 0
        if d_b:
            blobs.append((d_off, d_b))
            cursor += _align_up(len(d_b))
        a_off = cursor if a_b else 0
        if a_b:
            blobs.append((a_off, a_b))
            cursor += _align_up(len(a_b))
        s_off = cursor if s_b else 0
        if s_b:
            blobs.append((s_off, s_b))
            cursor += _align_up(len(s_b))

        flags = int(t.get("flags", TFLAG_GPU_RESIDENT))
        if flags & TFLAG_GPU_RESIDENT:
            gpu_arena += (_align_up(len(d_b)) if d_b else 0) + (_align_up(len(a_b)) if a_b else 0) + (_align_up(len(s_b)) if s_b else 0)

        entries.append({
            "name": t["name"],
            "dtype": t["dtype"],
            "flags": flags,
            "layer_id": t.get("layer_id", -1),
            "wht_block": t.get("wht_block", 0),
            "group_size": t.get("group_size", 0),
            "ndim": t["ndim"],
            "shape": t["shape"],
            "tensor_scale": t.get("tensor_scale", 1.0),
            "data_offset": d_off,
            "data_bytes": len(d_b),
            "aux_offset": a_off,
            "aux_bytes": len(a_b),
            "scale_offset": s_off,
            "scale_bytes": len(s_b),
        })

    hdr = {
        "num_tensors": len(entries),
        "data_offset": data_start,
        "total_file_bytes": cursor,
        "gpu_arena_bytes": gpu_arena,
    }
    if hdr_overrides:
        hdr.update(hdr_overrides)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(pack_q4sm120_header(hdr))
        for e in entries:
            f.write(pack_q4sm120_entry(e))
        cur_pos = f.tell()
        if cur_pos < data_start:
            f.write(b"\x00" * (data_start - cur_pos))
        for off, blob in blobs:
            assert f.tell() == off
            f.write(blob)
            pad = _align_up(len(blob)) - len(blob)
            if pad:
                f.write(b"\x00" * pad)
        assert f.tell() == cursor


# ---------------------------------------------------------------------------
# Layer 2: Cross-Language Python <-> CUDA Bitwise Twin + WHT Gate (`twin`)
# ---------------------------------------------------------------------------
def _make_adversarial_matrices() -> List[Tuple[str, List[List[float]]]]:
    """5 deterministic adversarial matrices (K multiple of 64 for WHT-32 & WHT-64)."""
    k = 128
    # 1. Identity (64 x 128)
    m_id = [[1.0 if r == c else 0.0 for c in range(k)] for r in range(64)]
    # 2. Single Impulse (16 x 128)
    m_imp = [[0.0] * k for _ in range(16)]
    m_imp[3][77] = 17.25
    # 3. Extreme Outliers 1000.0 + 1e-4 (16 x 128)
    m_out = [
        [1000.0 if (c == (r * 7) % k) else (1e-4 * (((r + c) % 5) - 2)) for c in range(k)]
        for r in range(16)
    ]
    # 4. All-Negative (16 x 128)
    m_neg = [[-0.15 - 0.07 * ((r * 13 + c * 3) % 19) for c in range(k)] for r in range(16)]
    # 5. Odd / Non-Aligned Rows (37 x 192)
    k_odd = 192
    m_odd = [
        [math.sin(0.37 * r + 0.19 * c) * 2.5 + math.cos(0.11 * r * c) * 0.4 for c in range(k_odd)]
        for r in range(37)
    ]
    return [
        ("identity", m_id),
        ("single_impulse", m_imp),
        ("extreme_outliers", m_out),
        ("all_negative", m_neg),
        ("odd_nonaligned_37x192", m_odd),
    ]


def _run_cuda_bin(cmd: List[str], lock_file: Optional[str]) -> None:
    full = [shutil.which("flock"), lock_file] + cmd if (lock_file and shutil.which("flock")) else cmd
    p = subprocess.run(full, capture_output=True, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"CUDA verifier failed (rc={p.returncode}): {full}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")


def _write_f32_bin(path: Path, vals: Sequence[float]) -> None:
    arr = array.array("f", vals)
    path.write_bytes(arr.tobytes())


def _read_f32_bin(path: Path) -> List[float]:
    arr = array.array("f")
    arr.frombytes(path.read_bytes())
    return list(arr)


def run_layer2_twin(cuda_bin: Path, lock_file: Optional[str] = DEFAULT_LOCK_FILE) -> Dict[str, Any]:
    if not cuda_bin.is_file():
        return {"layer": 2, "name": "twin", "pass": False, "errors": [f"CUDA verifier binary not found: {cuda_bin}"]}

    mats = _make_adversarial_matrices()
    dequant_results: List[Dict[str, Any]] = []
    wht_results: List[Dict[str, Any]] = []
    errors: List[str] = []

    with tempfile.TemporaryDirectory(prefix="q4sm120_twin_") as td:
        tdir = Path(td)
        tensors: List[Dict[str, Any]] = []
        py_refs: Dict[str, List[float]] = {}

        for mname, mat in mats:
            rows, k = len(mat), len(mat[0])
            # NVFP4
            d4, s4, ts4 = py_encode_nvfp4(mat)
            tname4 = f"{mname}.nvfp4"
            tensors.append({
                "name": tname4, "dtype": DTYPE_NVFP4, "flags": TFLAG_GPU_RESIDENT,
                "layer_id": 0, "wht_block": 0, "group_size": 16, "ndim": 2, "shape": [rows, k],
                "tensor_scale": ts4, "data": d4, "scale": s4,
            })
            py_refs[tname4] = py_dequant_nvfp4(d4, s4, rows, k, ts4)

            # HQ2_G32 (WHT-64 rotated)
            w64 = py_wht_rows(mat, 64)
            d2, s2, ts2 = py_encode_hq2_g32(w64)
            tname2 = f"{mname}.hq2_g32"
            tensors.append({
                "name": tname2, "dtype": DTYPE_HQ2_G32, "flags": TFLAG_GPU_RESIDENT | TFLAG_HADAMARD_K,
                "layer_id": 0, "wht_block": 64, "group_size": 32, "ndim": 2, "shape": [rows, k],
                "tensor_scale": ts2, "data": d2, "scale": s2,
            })
            py_refs[tname2] = py_dequant_hq2_g32(d2, s2, rows, k, ts2)

            # HQ3_G32 (WHT-32 rotated)
            w32 = py_wht_rows(mat, 32)
            d3, a3, s3, ts3 = py_encode_hq3_g32(w32)
            tname3 = f"{mname}.hq3_g32"
            tensors.append({
                "name": tname3, "dtype": DTYPE_HQ3_G32, "flags": TFLAG_GPU_RESIDENT | TFLAG_HADAMARD_K,
                "layer_id": 0, "wht_block": 32, "group_size": 32, "ndim": 2, "shape": [rows, k],
                "tensor_scale": ts3, "data": d3, "aux": a3, "scale": s3,
            })
            py_refs[tname3] = py_dequant_hq3_g32(d3, a3, s3, rows, k, ts3)

        mini_path = tdir / "mini_twin.q4sm120"
        write_mini_q4sm120(mini_path, tensors)
        # Verify mini fixture passes Layer 1 binary contract (without canonical 40L name requirement)
        l1_mini = run_layer1_contract(mini_path, expect_layers="none", skip_checksums=True)
        if not l1_mini["pass"]:
            errors.append(f"Mini .q4sm120 fixture failed Layer 1 contract: {l1_mini['errors']}")

        # Part A: 15x Exact Bitwise Dequant Identity (5 adversarial matrices x 3 dtypes)
        for t in tensors:
            tname = t["name"]
            out_bin = tdir / f"{tname}.f32"
            _run_cuda_bin(
                [str(cuda_bin), "dequant", "--q4sm120", str(mini_path), "--tensor", tname, "--out-f32", str(out_bin)],
                lock_file=lock_file,
            )
            cuda_vals = _read_f32_bin(out_bin)
            ref_vals = py_refs[tname]
            assert len(cuda_vals) == len(ref_vals)
            max_abs = 0.0
            non_finite = 0
            for c, r in zip(cuda_vals, ref_vals, strict=True):
                if not math.isfinite(c) or not math.isfinite(r):
                    non_finite += 1
                else:
                    d = abs(c - r)
                    if d > max_abs:
                        max_abs = d
            ok = (non_finite == 0 and max_abs == 0.0)
            dequant_results.append({
                "tensor": tname,
                "dtype": DTYPE_NAMES[t["dtype"]],
                "elems": len(ref_vals),
                "max_abs": max_abs,
                "non_finite": non_finite,
                "pass": ok,
            })
            if not ok:
                errors.append(f"Bitwise dequant mismatch on {tname}: max_abs={max_abs}, non_finite={non_finite}")

        # Part B: WHT Mathematical Invariants & Cross-Language Dot Invariance (block=32 & 64)
        for blk in (32, 64):
            # Test on odd_nonaligned_37x192 (contains mixed signs, arbitrary floats, non-power-of-2 rows)
            _, mat = mats[-1]
            rows, k = len(mat), len(mat[0])
            flat_in = [_f32(v) for row in mat for v in row]
            in_p = tdir / f"wht_in_{blk}.f32"
            out1_p = tdir / f"wht_out1_{blk}.f32"
            out2_p = tdir / f"wht_out2_{blk}.f32"
            _write_f32_bin(in_p, flat_in)

            # 1. Forward WHT on GPU
            _run_cuda_bin(
                [str(cuda_bin), "wht", "--block", str(blk), "--rows", str(rows), "--k", str(k),
                 "--in-f32", str(in_p), "--out-f32", str(out1_p)],
                lock_file=lock_file,
            )
            # 2. Second WHT on GPU (Involution: WHT(WHT(x)) == x)
            _run_cuda_bin(
                [str(cuda_bin), "wht", "--block", str(blk), "--rows", str(rows), "--k", str(k),
                 "--in-f32", str(out1_p), "--out-f32", str(out2_p)],
                lock_file=lock_file,
            )
            cuda_w1 = _read_f32_bin(out1_p)
            cuda_w2 = _read_f32_bin(out2_p)
            py_w1 = [v for row in py_wht_rows(mat, blk) for v in row]

            inv_err = max(abs(a - b) for a, b in zip(cuda_w2, flat_in, strict=True))
            py_cuda_err = max(abs(a - b) for a, b in zip(cuda_w1, py_w1, strict=True))
            n_in = math.sqrt(sum(v * v for v in flat_in))
            n_out = math.sqrt(sum(v * v for v in cuda_w1))
            parseval_rel = abs(n_out - n_in) / max(n_in, 1e-12)

            # 3. Cross-Language Dot Invariance: dot(WHT_cuda(x), WHT_py(w)) == dot(x, w)
            x_vec = [_f32(math.cos(0.23 * j) * 1.7 - 0.3) for j in range(k)]
            x_p = tdir / f"x_{blk}.f32"
            wrot_p = tdir / f"wrot_py_{blk}.f32"
            y_p = tdir / f"y_dot_{blk}.f32"
            _write_f32_bin(x_p, x_vec)
            _write_f32_bin(wrot_p, py_w1)
            _run_cuda_bin(
                [str(cuda_bin), "wht-dot", "--block", str(blk), "--rows", str(rows), "--k", str(k),
                 "--x-f32", str(x_p), "--wrot-f32", str(wrot_p), "--out-f32", str(y_p)],
                lock_file=lock_file,
            )
            y_cuda = _read_f32_bin(y_p)
            y_ref = [sum(x_vec[j] * mat[r][j] for j in range(k)) for r in range(rows)]
            dot_max_abs = max(abs(a - b) for a, b in zip(y_cuda, y_ref, strict=True))
            dot_rel = dot_max_abs / max(max(abs(v) for v in y_ref), 1e-12)

            ok = (inv_err < 1e-5 and py_cuda_err < 1e-5 and parseval_rel < 1e-5 and dot_rel < 1e-5)
            wht_results.append({
                "wht_block": blk,
                "shape": [rows, k],
                "involution_max_abs": round(inv_err, 9),
                "parseval_rel_err": round(parseval_rel, 9),
                "py_vs_cuda_wht_max_abs": round(py_cuda_err, 9),
                "cross_lang_dot_max_abs": round(dot_max_abs, 9),
                "cross_lang_dot_rel_err": round(dot_rel, 9),
                "pass": ok,
            })
            if not ok:
                errors.append(
                    f"WHT-{blk} invariant failed: inv={inv_err}, parseval={parseval_rel}, py_cuda={py_cuda_err}, dot_rel={dot_rel}"
                )

    return {
        "layer": 2,
        "name": "twin",
        "timestamp": _utc_now(),
        "cuda_bin": str(cuda_bin),
        "dequant_tests": len(dequant_results),
        "dequant_passed": sum(1 for r in dequant_results if r["pass"]),
        "dequant_results": dequant_results,
        "wht_results": wht_results,
        "errors": errors,
        "pass": len(errors) == 0,
    }


# ---------------------------------------------------------------------------
# Layer 3: Per-Layer Activation Output SQNR & Auto-Promotion Gate (`sqnr`)
# ---------------------------------------------------------------------------
def _cosine_and_sqnr(y_ref: Sequence[float], y_q: Sequence[float]) -> Tuple[float, float, float]:
    dot = 0.0
    nr = 0.0
    nq = 0.0
    err2 = 0.0
    max_abs = 0.0
    for r, q in zip(y_ref, y_q, strict=True):
        d = r - q
        if abs(d) > max_abs:
            max_abs = abs(d)
        dot += r * q
        nr += r * r
        nq += q * q
        err2 += d * d
    cos = dot / (math.sqrt(nr) * math.sqrt(nq)) if (nr > 0.0 and nq > 0.0) else (1.0 if nr == nq else 0.0)
    sqnr_db = 99.0 if err2 <= 1e-30 else (10.0 * math.log10(max(nr, 1e-30) / err2))
    return cos, sqnr_db, max_abs


def evaluate_sqnr_tensor(
    name: str,
    dtype_name: str,
    x_calib: List[List[float]],
    w_orig: List[List[float]],
    w_q_dequant: List[List[float]],
    wht_block: int = 0,
    min_cos: float = 0.990,
    min_sqnr_db: float = 18.0,
) -> Dict[str, Any]:
    """Compute Y_ref = X @ W_orig^T vs Y_q = WHT(X) @ dequant(W_q)^T and promotion verdict."""
    x_q = py_wht_rows(x_calib, wht_block) if wht_block in (32, 64) else x_calib
    m = len(x_calib)
    n = len(w_orig)
    k = len(w_orig[0])

    if _np is not None:
        xr = _np.asarray(x_calib, dtype=_np.float64)
        xq = _np.asarray(x_q, dtype=_np.float64)
        wr = _np.asarray(w_orig, dtype=_np.float64)
        wq = _np.asarray(w_q_dequant, dtype=_np.float64)
        y_ref = (xr @ wr.T).ravel()
        y_q = (xq @ wq.T).ravel()
        nr = float(_np.dot(y_ref, y_ref))
        nq = float(_np.dot(y_q, y_q))
        diff = y_ref - y_q
        err2 = float(_np.dot(diff, diff))
        cos = float(_np.dot(y_ref, y_q)) / (math.sqrt(nr * nq)) if (nr > 0 and nq > 0) else 1.0
        sqnr_db = 99.0 if err2 <= 1e-30 else 10.0 * math.log10(max(nr, 1e-30) / err2)
        max_abs = float(_np.max(_np.abs(diff))) if diff.size else 0.0
    else:
        y_ref_l: List[float] = []
        y_q_l: List[float] = []
        for i in range(m):
            xi, xqi = x_calib[i], x_q[i]
            for r in range(n):
                wr_row, wq_row = w_orig[r], w_q_dequant[r]
                y_ref_l.append(sum(xi[c] * wr_row[c] for c in range(k)))
                y_q_l.append(sum(xqi[c] * wq_row[c] for c in range(k)))
        cos, sqnr_db, max_abs = _cosine_and_sqnr(y_ref_l, y_q_l)

    passed = (cos >= min_cos) and (sqnr_db >= min_sqnr_db)
    if passed:
        action = "OK"
    elif dtype_name == "HQ2_G32":
        action = "PROMOTE_TO_NVFP4" if (sqnr_db < 12.0 or cos < 0.970) else "PROMOTE_TO_HQ3"
    elif dtype_name == "HQ3_G32":
        action = "PROMOTE_TO_NVFP4"
    else:
        action = "FLAG_CRITICAL"

    return {
        "tensor": name,
        "dtype": dtype_name,
        "wht_block": wht_block,
        "shape": [n, k],
        "calib_tokens": m,
        "output_cos": round(cos, 6),
        "sqnr_db": round(sqnr_db, 3),
        "max_abs_err": round(max_abs, 6),
        "action": action,
        "pass": passed,
    }


def run_layer3_sqnr_from_npz(npz_path: Path, min_cos: float = 0.990, min_sqnr_db: float = 18.0) -> Dict[str, Any]:
    if _np is None:
        raise RuntimeError("numpy is required to load .npz bundles for Layer 3 sqnr")
    z = _np.load(npz_path, allow_pickle=False)
    meta = json.loads(str(z["meta_json"])) if "meta_json" in z else {}
    results: List[Dict[str, Any]] = []
    # Expect keys: x_calib, w_orig__<name>, w_q__<name> (or single x_calib, w_orig, w_q)
    if "w_orig" in z and "w_q" in z:
        x_c = z["x_calib"].tolist()
        results.append(evaluate_sqnr_tensor(
            name=meta.get("name", "tensor_0"),
            dtype_name=meta.get("dtype", "HQ2_G32"),
            x_calib=x_c,
            w_orig=z["w_orig"].tolist(),
            w_q_dequant=z["w_q"].tolist(),
            wht_block=int(meta.get("wht_block", 0)),
            min_cos=min_cos,
            min_sqnr_db=min_sqnr_db,
        ))
    else:
        for k in sorted(z.files):
            if not k.startswith("w_orig__"):
                continue
            tname = k[len("w_orig__") :]
            tmeta = meta.get(tname, {})
            x_key = f"x_calib__{tname}" if f"x_calib__{tname}" in z else "x_calib"
            results.append(evaluate_sqnr_tensor(
                name=tname,
                dtype_name=tmeta.get("dtype", "HQ2_G32"),
                x_calib=z[x_key].tolist(),
                w_orig=z[k].tolist(),
                w_q_dequant=z[f"w_q__{tname}"].tolist(),
                wht_block=int(tmeta.get("wht_block", 0)),
                min_cos=min_cos,
                min_sqnr_db=min_sqnr_db,
            ))
    promotions = [r for r in results if not r["pass"]]
    return {
        "layer": 3,
        "name": "sqnr",
        "timestamp": _utc_now(),
        "thresholds": {"min_cos": min_cos, "min_sqnr_db": min_sqnr_db},
        "tensors_evaluated": len(results),
        "promotions_required": len(promotions),
        "promotions": [{"tensor": r["tensor"], "action": r["action"], "cos": r["output_cos"], "sqnr_db": r["sqnr_db"]} for r in promotions],
        "results": results,
        "pass": len(promotions) == 0,
    }


# ---------------------------------------------------------------------------
# Layer 4: Prefill vs Decode Equivalence Gate (`equiv`)
# ---------------------------------------------------------------------------
def _load_f32_array(path: Path, shape: Optional[Tuple[int, ...]] = None):
    if path.suffix == ".npz":
        if _np is None:
            raise RuntimeError("numpy required to read .npz")
        return _np.load(path, allow_pickle=False)
    if path.suffix == ".npy":
        if _np is None:
            raise RuntimeError("numpy required to read .npy")
        return _np.load(path, allow_pickle=False)
    raw = _read_f32_bin(path)
    if _np is not None:
        arr = _np.asarray(raw, dtype=_np.float64)
        return arr.reshape(shape) if shape else arr
    return raw


def run_layer4_equiv(
    prefill_logits: Any,
    decode_logits: Any,
    prefill_gdn_states: Optional[Any] = None,
    decode_gdn_states: Optional[Any] = None,
    min_cos: float = 0.9999,
) -> Dict[str, Any]:
    errors: List[str] = []
    # Expect logits shape [T, V] (or 1D [V])
    if _np is not None:
        pl = _np.asarray(prefill_logits, dtype=_np.float64)
        dl = _np.asarray(decode_logits, dtype=_np.float64)
        if pl.ndim == 1:
            pl = pl[None, :]
            dl = dl[None, :]
        if pl.shape != dl.shape:
            return {"layer": 4, "name": "equiv", "pass": False, "errors": [f"Logit shape mismatch: {pl.shape} vs {dl.shape}"]}
        T = pl.shape[0]
        tok_cos: List[float] = []
        top1_matches = 0
        first_div_tok: Optional[int] = None
        for t in range(T):
            cos, _, _ = _cosine_and_sqnr(pl[t].tolist(), dl[t].tolist())
            tok_cos.append(cos)
            if int(_np.argmax(pl[t])) == int(_np.argmax(dl[t])):
                top1_matches += 1
            if cos < min_cos and first_div_tok is None:
                first_div_tok = t
        logits_max_abs = float(_np.max(_np.abs(pl - dl)))
        logits_min_cos = min(tok_cos) if tok_cos else 1.0
        logits_mean_cos = sum(tok_cos) / len(tok_cos) if tok_cos else 1.0
    else:
        if len(prefill_logits) != len(decode_logits):
            return {"layer": 4, "name": "equiv", "pass": False, "errors": ["Logit length mismatch"]}
        T = len(prefill_logits)
        tok_cos = []
        top1_matches = 0
        first_div_tok = None
        logits_max_abs = 0.0
        for t in range(T):
            cos, _, ma = _cosine_and_sqnr(prefill_logits[t], decode_logits[t])
            tok_cos.append(cos)
            logits_max_abs = max(logits_max_abs, ma)
            p_top = max(range(len(prefill_logits[t])), key=lambda i: prefill_logits[t][i])
            d_top = max(range(len(decode_logits[t])), key=lambda i: decode_logits[t][i])
            if p_top == d_top:
                top1_matches += 1
            if cos < min_cos and first_div_tok is None:
                first_div_tok = t
        logits_min_cos = min(tok_cos) if tok_cos else 1.0
        logits_mean_cos = sum(tok_cos) / len(tok_cos) if tok_cos else 1.0

    if logits_min_cos < min_cos:
        errors.append(f"Logits min_cos={logits_min_cos:.6f} < {min_cos} (first_divergent_token={first_div_tok})")

    gdn_report: Dict[str, Any] = {"checked": False}
    if prefill_gdn_states is not None and decode_gdn_states is not None:
        if _np is not None:
            ps = _np.asarray(prefill_gdn_states, dtype=_np.float64)
            ds = _np.asarray(decode_gdn_states, dtype=_np.float64)
            if ps.shape != ds.shape:
                errors.append(f"GDN state shape mismatch: {ps.shape} vs {ds.shape}")
            else:
                n_layers = ps.shape[0]
                layer_cos: List[float] = []
                first_div_layer: Optional[int] = None
                for l_idx in range(n_layers):
                    cos, _, _ = _cosine_and_sqnr(ps[l_idx].ravel().tolist(), ds[l_idx].ravel().tolist())
                    layer_cos.append(round(cos, 7))
                    if cos < min_cos and first_div_layer is None:
                        first_div_layer = l_idx
                gdn_report = {
                    "checked": True,
                    "num_gdn_layers": n_layers,
                    "min_layer_cos": min(layer_cos) if layer_cos else 1.0,
                    "first_divergent_gdn_layer": first_div_layer,
                    "per_layer_cos": layer_cos,
                }
                if gdn_report["min_layer_cos"] < min_cos:
                    errors.append(
                        f"GDN state min_cos={gdn_report['min_layer_cos']} < {min_cos} (first_gdn_layer={first_div_layer})"
                    )
        else:
            n_layers = len(prefill_gdn_states)
            layer_cos = []
            first_div_layer = None
            for l_idx in range(n_layers):
                cos, _, _ = _cosine_and_sqnr(prefill_gdn_states[l_idx], decode_gdn_states[l_idx])
                layer_cos.append(round(cos, 7))
                if cos < min_cos and first_div_layer is None:
                    first_div_layer = l_idx
            gdn_report = {
                "checked": True,
                "num_gdn_layers": n_layers,
                "min_layer_cos": min(layer_cos) if layer_cos else 1.0,
                "first_divergent_gdn_layer": first_div_layer,
                "per_layer_cos": layer_cos,
            }
            if gdn_report["min_layer_cos"] < min_cos:
                errors.append(f"GDN state min_cos={gdn_report['min_layer_cos']} < {min_cos}")

    return {
        "layer": 4,
        "name": "equiv",
        "timestamp": _utc_now(),
        "tokens": T,
        "min_cos_threshold": min_cos,
        "logits": {
            "min_cos": round(logits_min_cos, 7),
            "mean_cos": round(logits_mean_cos, 7),
            "max_abs_err": round(logits_max_abs, 6),
            "top1_agreement_pct": round(100.0 * top1_matches / max(T, 1), 2),
            "first_divergent_token": first_div_tok,
        },
        "gdn_states": gdn_report,
        "errors": errors,
        "pass": len(errors) == 0,
    }


# ---------------------------------------------------------------------------
# Layer 5: Golden Logits PPL + KL-Divergence + 40L Router Top-8 Overlap (`golden`)
# ---------------------------------------------------------------------------
def _log_softmax_row(row: Sequence[float]) -> List[float]:
    m = max(row)
    exps = [math.exp(x - m) for x in row]
    lse = m + math.log(sum(exps))
    return [x - lse for x in row]


def _normalize_router_top8(arr: Any) -> Optional[List[List[List[int]]]]:
    """Accept router_top8 shaped [L, T, K] or [T, L, K] (when L==40 or L==4) and normalize to [L, T, K]."""
    if arr is None:
        return None
    if _np is not None and isinstance(arr, _np.ndarray):
        if arr.ndim == 3:
            if arr.shape[1] == 40 and arr.shape[0] != 40:
                arr = _np.transpose(arr, (1, 0, 2))
            elif arr.shape[1] == 4 and arr.shape[0] not in (4, 40):
                arr = _np.transpose(arr, (1, 0, 2))
        return arr.tolist()
    return arr


def run_layer5_golden_compact(
    ref_target_lp: Sequence[float],
    ours_target_lp: Sequence[float],
    ref_top_ids: Sequence[Sequence[int]],
    ref_top_lp: Sequence[Sequence[float]],
    ours_top_ids: Sequence[Sequence[int]],
    ours_top_lp: Sequence[Sequence[float]],
    ref_router_top8: Optional[Sequence[Sequence[Sequence[int]]]] = None,
    ours_router_top8: Optional[Sequence[Sequence[Sequence[int]]]] = None,
    max_mean_kl: float = 0.05,
    max_rel_ppl_pct: float = 5.0,
    min_top1_pct: float = 85.0,
    min_router_overlap: float = 0.75,
) -> Dict[str, Any]:
    """RAM-safe compact Layer 5 golden check using full-vocab target_log_probs + top-K log-probs."""
    errors: List[str] = []
    T = len(ref_target_lp)
    if T == 0 or len(ours_target_lp) != T:
        return {"layer": 5, "name": "golden", "pass": False, "errors": ["Empty or mismatched target_log_probs"]}

    kls: List[float] = []
    top1_hits = 0
    top5_hits = 0
    nll_ref = -sum(float(x) for x in ref_target_lp)
    nll_ours = -sum(float(x) for x in ours_target_lp)

    for t in range(T):
        r_ids = [int(x) for x in ref_top_ids[t]]
        r_lp = [float(x) for x in ref_top_lp[t]]
        o_ids = [int(x) for x in ours_top_ids[t]]
        o_lp = [float(x) for x in ours_top_lp[t]]
        if r_ids and o_ids:
            if r_ids[0] == o_ids[0]:
                top1_hits += 1
            if o_ids[0] in r_ids[:5]:
                top5_hits += 1
        # Truncated KL(P_ref || P_ours) over ref top-K support using floor log-prob for missing tokens
        o_map = {tid: lp for tid, lp in zip(o_ids, o_lp, strict=True)}
        o_floor = min(o_lp) - 1.0 if o_lp else -20.0
        p_sum = 0.0
        kl_t = 0.0
        for tid, lrv in zip(r_ids, r_lp, strict=True):
            p = math.exp(lrv)
            lov = o_map.get(tid, o_floor)
            kl_t += p * (lrv - lov)
            p_sum += p
        if p_sum > 1e-12:
            kl_t /= p_sum
        kls.append(max(0.0, kl_t))

    mean_kl = sum(kls) / T
    max_kl = max(kls)
    top1_pct = 100.0 * top1_hits / T
    top5_pct = 100.0 * top5_hits / T

    ppl_ref = math.exp(nll_ref / T)
    ppl_ours = math.exp(nll_ours / T)
    rel_ppl_pct = ((ppl_ours - ppl_ref) / max(ppl_ref, 1e-12)) * 100.0
    ppl_info = {
        "computed": True,
        "ref_ppl": round(ppl_ref, 4),
        "ours_ppl": round(ppl_ours, 4),
        "delta_ppl": round(ppl_ours - ppl_ref, 4),
        "rel_ppl_pct": round(rel_ppl_pct, 3),
    }
    if rel_ppl_pct > max_rel_ppl_pct:
        errors.append(f"Relative PPL degradation {rel_ppl_pct:+.2f}% > {max_rel_ppl_pct:.2f}%")
    if mean_kl > max_mean_kl:
        errors.append(f"Mean KL(P_ref || P_ours)={mean_kl:.5f} > {max_mean_kl}")
    if top1_pct < min_top1_pct:
        errors.append(f"Top-1 agreement {top1_pct:.2f}% < {min_top1_pct:.2f}%")

    router_info: Dict[str, Any] = {"checked": False}
    if ref_router_top8 is not None and ours_router_top8 is not None:
        L = len(ref_router_top8)
        per_layer_overlap: List[float] = []
        first_div_layer: Optional[int] = None
        for l_idx in range(L):
            tok_ov: List[float] = []
            for t in range(min(len(ref_router_top8[l_idx]), len(ours_router_top8[l_idx]))):
                s_ref = set(int(x) for x in ref_router_top8[l_idx][t])
                s_ours = set(int(x) for x in ours_router_top8[l_idx][t])
                tok_ov.append(len(s_ref & s_ours) / max(len(s_ref), 1))
            mean_ov = sum(tok_ov) / max(len(tok_ov), 1)
            per_layer_overlap.append(round(mean_ov, 4))
            if mean_ov < min_router_overlap and first_div_layer is None:
                first_div_layer = l_idx
        router_info = {
            "checked": True,
            "num_layers": L,
            "min_layer_overlap": min(per_layer_overlap) if per_layer_overlap else 1.0,
            "mean_overlap": round(sum(per_layer_overlap) / max(L, 1), 4),
            "first_divergent_layer": first_div_layer,
            "per_layer_overlap_at_8": per_layer_overlap,
        }
        if first_div_layer is not None:
            errors.append(
                f"Router Overlap@8 dropped below {min_router_overlap} at Layer {first_div_layer} "
                f"(overlap={per_layer_overlap[first_div_layer]})"
            )

    return {
        "layer": 5,
        "name": "golden",
        "mode": "compact_top64_logprobs",
        "timestamp": _utc_now(),
        "tokens": T,
        "mean_kl": round(mean_kl, 6),
        "max_kl": round(max_kl, 6),
        "top1_agreement_pct": round(top1_pct, 2),
        "top5_in_ref_pct": round(top5_pct, 2),
        "ppl": ppl_info,
        "router_top8": router_info,
        "errors": errors,
        "pass": len(errors) == 0,
    }


def run_layer5_golden(
    ref_logits: Sequence[Sequence[float]],
    ours_logits: Sequence[Sequence[float]],
    target_ids: Optional[Sequence[int]] = None,
    ref_router_top8: Optional[Sequence[Sequence[Sequence[int]]]] = None,
    ours_router_top8: Optional[Sequence[Sequence[Sequence[int]]]] = None,
    max_mean_kl: float = 0.05,
    max_rel_ppl_pct: float = 5.0,
    min_top1_pct: float = 85.0,
    min_router_overlap: float = 0.75,
) -> Dict[str, Any]:
    errors: List[str] = []
    T = len(ref_logits)
    if T == 0 or len(ours_logits) != T:
        return {"layer": 5, "name": "golden", "pass": False, "errors": ["Empty or mismatched logits length"]}

    kls: List[float] = []
    nll_ref = 0.0
    nll_ours = 0.0
    top1_hits = 0
    top5_hits = 0

    for t in range(T):
        r_row = [float(v) for v in ref_logits[t]]
        o_row = [float(v) for v in ours_logits[t]]
        lr = _log_softmax_row(r_row)
        lo = _log_softmax_row(o_row)
        kl = sum(math.exp(lrv) * (lrv - lov) for lrv, lov in zip(lr, lo, strict=True))
        kls.append(max(0.0, kl))

        r_top5 = sorted(range(len(r_row)), key=lambda i: r_row[i], reverse=True)[:5]
        o_top5 = sorted(range(len(o_row)), key=lambda i: o_row[i], reverse=True)[:5]
        if r_top5[0] == o_top5[0]:
            top1_hits += 1
        if o_top5[0] in r_top5:
            top5_hits += 1

        if target_ids is not None:
            tid = int(target_ids[t])
            nll_ref -= lr[tid]
            nll_ours -= lo[tid]

    mean_kl = sum(kls) / T
    max_kl = max(kls)
    top1_pct = 100.0 * top1_hits / T
    top5_pct = 100.0 * top5_hits / T

    ppl_info: Dict[str, Any] = {"computed": False}
    if target_ids is not None:
        ppl_ref = math.exp(nll_ref / T)
        ppl_ours = math.exp(nll_ours / T)
        rel_ppl_pct = ((ppl_ours - ppl_ref) / max(ppl_ref, 1e-12)) * 100.0
        ppl_info = {
            "computed": True,
            "ref_ppl": round(ppl_ref, 4),
            "ours_ppl": round(ppl_ours, 4),
            "delta_ppl": round(ppl_ours - ppl_ref, 4),
            "rel_ppl_pct": round(rel_ppl_pct, 3),
        }
        if rel_ppl_pct > max_rel_ppl_pct:
            errors.append(f"Relative PPL degradation {rel_ppl_pct:+.2f}% > {max_rel_ppl_pct:.2f}%")

    if mean_kl > max_mean_kl:
        errors.append(f"Mean KL(P_ref || P_ours)={mean_kl:.5f} > {max_mean_kl}")
    if top1_pct < min_top1_pct:
        errors.append(f"Top-1 agreement {top1_pct:.2f}% < {min_top1_pct:.2f}%")

    router_info: Dict[str, Any] = {"checked": False}
    if ref_router_top8 is not None and ours_router_top8 is not None:
        L = len(ref_router_top8)
        per_layer_overlap: List[float] = []
        first_div_layer: Optional[int] = None
        for l_idx in range(L):
            tok_ov: List[float] = []
            for t in range(len(ref_router_top8[l_idx])):
                s_ref = set(int(x) for x in ref_router_top8[l_idx][t])
                s_ours = set(int(x) for x in ours_router_top8[l_idx][t])
                denom = max(len(s_ref), 1)
                tok_ov.append(len(s_ref & s_ours) / denom)
            mean_ov = sum(tok_ov) / max(len(tok_ov), 1)
            per_layer_overlap.append(round(mean_ov, 4))
            if mean_ov < min_router_overlap and first_div_layer is None:
                first_div_layer = l_idx
        router_info = {
            "checked": True,
            "num_layers": L,
            "min_layer_overlap": min(per_layer_overlap) if per_layer_overlap else 1.0,
            "mean_overlap": round(sum(per_layer_overlap) / max(L, 1), 4),
            "first_divergent_layer": first_div_layer,
            "per_layer_overlap_at_8": per_layer_overlap,
        }
        if first_div_layer is not None:
            errors.append(
                f"Router Overlap@8 dropped below {min_router_overlap} at Layer {first_div_layer} "
                f"(overlap={per_layer_overlap[first_div_layer]})"
            )

    return {
        "layer": 5,
        "name": "golden",
        "timestamp": _utc_now(),
        "tokens": T,
        "mean_kl": round(mean_kl, 6),
        "max_kl": round(max_kl, 6),
        "top1_agreement_pct": round(top1_pct, 2),
        "top5_in_ref_pct": round(top5_pct, 2),
        "ppl": ppl_info,
        "router_top8": router_info,
        "errors": errors,
        "pass": len(errors) == 0,
    }


# ---------------------------------------------------------------------------
# Layer 6: Zero-Temp Behavioral & Anti-Repetition Gate (`smoke`)
# ---------------------------------------------------------------------------
def _tokenize_for_ngrams(text: str) -> List[str]:
    # Word tokens for Latin/digits + individual CJK characters so Chinese & English both work!
    return re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s\w]", text)


def analyze_smoke_case(
    case_id: str,
    text: str,
    must_contain: Sequence[str] = (),
    must_match_regex: Sequence[str] = (),
    min_tokens: int = 8,
    max_ngram_repeats: int = 3,
    max_char_run: int = 12,
) -> Dict[str, Any]:
    errors: List[str] = []
    toks = _tokenize_for_ngrams(text)
    if len(toks) < min_tokens:
        errors.append(f"Response too short ({len(toks)} < {min_tokens} tokens)")

    # Degenerate single-character run (e.g., "!!!!!!!!!!!!" or "aaaaaaaaaaaa")
    m_run = re.search(r"(.)\1{" + str(max_char_run - 1) + r",}", text)
    if m_run:
        errors.append(f"Degenerate character repetition run: {m_run.group(0)[:20]!r}")

    # Deterministic N-gram repetition-collapse detector (n = 4, 6, 8)
    ngram_max_counts: Dict[str, int] = {}
    for n in (4, 6, 8):
        if len(toks) >= n:
            c = collections.Counter(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))
            top_gram, top_cnt = c.most_common(1)[0]
            ngram_max_counts[f"{n}gram"] = top_cnt
            # Strict collapse guard: 6-gram or 8-gram repeating > max_ngram_repeats, or 4-gram > max_ngram_repeats+2
            lim = max_ngram_repeats + (2 if n == 4 else 0)
            if top_cnt > lim:
                errors.append(f"N-gram repetition collapse ({n}-gram repeated {top_cnt}x > {lim}): {' '.join(top_gram)}")
        else:
            ngram_max_counts[f"{n}gram"] = 0

    # Needle-in-a-Haystack / Exact-Answer checks
    missing_substrings = [s for s in must_contain if s not in text]
    if missing_substrings:
        errors.append(f"Missing exact answer/needle substring(s): {missing_substrings}")
    missing_regexes = [rx for rx in must_match_regex if not re.search(rx, text)]
    if missing_regexes:
        errors.append(f"Failed regex answer check(s): {missing_regexes}")

    return {
        "case_id": case_id,
        "token_count": len(toks),
        "ngram_max_counts": ngram_max_counts,
        "errors": errors,
        "pass": len(errors) == 0,
    }


def run_layer6_smoke(cases: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    results = [
        analyze_smoke_case(
            case_id=str(c.get("id", f"case_{i}")),
            text=str(c.get("output", "")),
            must_contain=c.get("must_contain") or [],
            must_match_regex=c.get("must_match_regex") or [],
            min_tokens=int(c.get("min_tokens", 8)),
            max_ngram_repeats=int(c.get("max_ngram_repeats", 3)),
        )
        for i, c in enumerate(cases)
    ]
    failed = [r for r in results if not r["pass"]]
    return {
        "layer": 6,
        "name": "smoke",
        "timestamp": _utc_now(),
        "total_cases": len(results),
        "passed_cases": len(results) - len(failed),
        "results": results,
        "pass": len(failed) == 0,
    }


# ---------------------------------------------------------------------------
# End-to-End 6-Layer Self-Test
# ---------------------------------------------------------------------------
def run_self_test(cuda_bin: Path, lock_file: Optional[str], real_file: Optional[Path]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"timestamp": _utc_now(), "layers": {}}

    with tempfile.TemporaryDirectory(prefix="q4sm120_selftest_") as td:
        tdir = Path(td)

        # Layer 1 self-test: synthesize a compact canonical 4-layer Qwen4 .q4sm120 + .engram4k
        # (using small dims H=64, E=2, Im=64, Is=64, V=128 so fixture is ~1 MiB & runs in <0.1s)
        hdr_ov = {
            "num_layers": 4, "hidden_size": 64, "num_experts": 2, "top_k": 2,
            "moe_intermediate": 64, "shared_intermediate": 64, "full_attn_interval": 4,
            "hc_count": 4, "hc_lowrank": 64, "qsa_hq": 4, "qsa_hkv": 2, "qsa_head_dim": 64,
            "gdn_hk": 4, "gdn_hv": 8, "gdn_head_dim": 64, "gdn_conv_k": 4,
            "ple_layer_id": 1, "ple_heads": 4, "vocab_size": 128, "default_wht_block": 64,
        }
        exp_map = expected_qwen4_canonical_tensors(hdr_ov, num_layers_override=4)
        synth_tensors: List[Dict[str, Any]] = []
        for nm, (il, sh) in sorted(exp_map.items()):
            ndim = len(sh)
            if ".moe.routed." in nm:
                _, k = sh[0] * sh[1], sh[2]
                dt = DTYPE_HQ3_G32 if nm.endswith(".down") else DTYPE_HQ2_G32
                flags = TFLAG_GPU_RESIDENT | TFLAG_HADAMARD_K | TFLAG_EXPERT_STACKED
                wht_b, gs = 64, 32
                d_sz, a_sz, s_sz = expected_plane_bytes(dt, ndim, sh)
                sc_bytes = struct.pack("<H", _f32_to_f16_bits(0.25)) * (s_sz // 2)
                synth_tensors.append({
                    "name": nm, "dtype": dt, "flags": flags, "layer_id": il,
                    "wht_block": wht_b, "group_size": gs, "ndim": ndim, "shape": list(sh),
                    "tensor_scale": 1.0, "data": b"\x55" * d_sz, "aux": b"\xAA" * a_sz, "scale": sc_bytes,
                })
            elif ndim == 2 and sh[1] >= 16 and (sh[1] % 16 == 0) and not nm.endswith(".conv1d"):
                dt = DTYPE_NVFP4
                flags = TFLAG_HOST_ONLY if nm == "embed_tokens.weight" else TFLAG_GPU_RESIDENT
                d_sz, a_sz, s_sz = expected_plane_bytes(dt, ndim, sh)
                synth_tensors.append({
                    "name": nm, "dtype": dt, "flags": flags, "layer_id": il,
                    "wht_block": 0, "group_size": 16, "ndim": ndim, "shape": list(sh),
                    "tensor_scale": 1.0, "data": b"\x21" * d_sz, "scale": b"\x38" * s_sz,
                })
            else:
                dt = DTYPE_F32
                d_sz, _, _ = expected_plane_bytes(dt, ndim, sh)
                synth_tensors.append({
                    "name": nm, "dtype": dt, "flags": TFLAG_GPU_RESIDENT, "layer_id": il,
                    "wht_block": 0, "group_size": 0, "ndim": ndim, "shape": list(sh),
                    "tensor_scale": 1.0, "data": struct.pack("<f", 0.5) * (d_sz // 4),
                })

        fix_path = tdir / "synthetic_4l.q4sm120"
        write_mini_q4sm120(fix_path, synth_tensors, hdr_overrides=hdr_ov)
        crc_hex, sha_hex = _stream_file_checksums(fix_path)
        Path(str(fix_path) + ".crc32").write_text(f"{crc_hex}  {fix_path.name}\n", encoding="utf-8")
        Path(str(fix_path) + ".sha256").write_text(f"{sha_hex}  {fix_path.name}\n", encoding="utf-8")

        # Synthesize valid .engram4k sidecar
        eng_path = tdir / "synthetic.engram4k"
        eng_payload = b"\x00" * 8192
        eng_hdr = struct.pack(_ENGRAM_FMT, Q4SM120_ENGRAM_MAGIC, 1, 4096, 16, 128, DTYPE_NVFP4, 72, 64, 4, 4096, len(eng_payload))
        eng_path.write_bytes(eng_hdr + b"\x00" * (4096 - len(eng_hdr)) + eng_payload)

        l1_res = run_layer1_contract(fix_path, expect_layers="4", engram_path=eng_path)
        summary["layers"]["L1_contract_synthetic_4l"] = l1_res

        if real_file and real_file.is_file():
            summary["layers"]["L1_contract_real"] = run_layer1_contract(real_file, expect_layers="auto")

        # Layer 2 self-test: Live GPU CUDA exact bitwise twin + WHT invariants
        l2_res = run_layer2_twin(cuda_bin, lock_file=lock_file)
        summary["layers"]["L2_twin_cuda"] = l2_res

        # Layer 3 self-test: SQNR pass (clean HQ3) + deterministic auto-promotion flag (noisy HQ2)
        k = 128
        x_cal = [[math.sin(0.31 * m + 0.17 * j) for j in range(k)] for m in range(8)]
        w_clean = [[math.cos(0.13 * r + 0.29 * j) for j in range(k)] for r in range(16)]
        w_clean_rot = py_wht_rows(w_clean, 64)
        d3, a3, s3, ts3 = py_encode_hq3_g32(w_clean_rot)
        wq_clean_flat = py_dequant_hq3_g32(d3, a3, s3, 16, k, ts3)
        wq_clean = [wq_clean_flat[r * k : (r + 1) * k] for r in range(16)]
        sq_good = evaluate_sqnr_tensor("L00.moe.routed.down", "HQ3_G32", x_cal, w_clean, wq_clean, wht_block=64, min_cos=0.985, min_sqnr_db=16.0)
        # Deliberately corrupted HQ2 triggers PROMOTE_TO_HQ3 / PROMOTE_TO_NVFP4
        wq_bad = [[v * 0.5 + 0.8 for v in row] for row in wq_clean]
        sq_bad = evaluate_sqnr_tensor("L00.moe.routed.up", "HQ2_G32", x_cal, w_clean, wq_bad, wht_block=64)
        summary["layers"]["L3_sqnr"] = {
            "pass": (sq_good["pass"] is True and sq_bad["pass"] is False and sq_bad["action"].startswith("PROMOTE_TO_")),
            "good_case": sq_good,
            "promotion_trigger_case": sq_bad,
        }

        # Layer 4 self-test: Prefill vs Decode equivalence (PASS + intentional divergence detection)
        pl = [[math.sin(0.2 * t + 0.1 * v) * 3.0 for v in range(64)] for t in range(16)]
        dl_ok = [[x + 1e-4 for x in row] for row in pl]
        ps = [[math.cos(0.1 * l + 0.05 * j) for j in range(64)] for l in range(30)]
        ds_ok = [[x + 1e-5 for x in row] for row in ps]
        l4_ok = run_layer4_equiv(pl, dl_ok, ps, ds_ok, min_cos=0.9999)
        ds_bad = [list(row) for row in ds_ok]
        ds_bad[11] = [-x for x in ds_bad[11]]  # Inject layer-11 divergence
        l4_bad = run_layer4_equiv(pl, dl_ok, ps, ds_bad, min_cos=0.9999)
        summary["layers"]["L4_equiv"] = {
            "pass": (l4_ok["pass"] is True and l4_bad["pass"] is False and l4_bad["gdn_states"]["first_divergent_gdn_layer"] == 11),
            "clean": l4_ok,
            "injected_layer11_divergence_detected": l4_bad["gdn_states"]["first_divergent_gdn_layer"],
        }

        # Layer 5 self-test: Golden logits PPL + KL + 40L Router Top-8 overlap
        ref_l = [[math.sin(0.3 * t + 0.2 * v) * 4.0 for v in range(64)] for t in range(12)]
        ours_l = [[x + 0.02 for x in row] for row in ref_l]
        tids = [max(range(64), key=lambda i: row[i]) for row in ref_l]
        ref_r = [[[((l + t + k_i) % 32) for k_i in range(8)] for t in range(12)] for l in range(40)]
        ours_r_ok = [[[x for x in tok] for tok in lyr] for lyr in ref_r]
        l5_ok = run_layer5_golden(ref_l, ours_l, tids, ref_r, ours_r_ok)
        ours_r_bad = [[[x for x in tok] for tok in lyr] for lyr in ref_r]
        ours_r_bad[17] = [[(x + 16) % 32 for x in tok] for tok in ours_r_bad[17]]
        l5_bad = run_layer5_golden(ref_l, ours_l, tids, ref_r, ours_r_bad)
        summary["layers"]["L5_golden"] = {
            "pass": (l5_ok["pass"] is True and l5_bad["pass"] is False and l5_bad["router_top8"]["first_divergent_layer"] == 17),
            "clean": {k: v for k, v in l5_ok.items() if k != "router_top8"},
            "clean_router_mean_overlap": l5_ok["router_top8"]["mean_overlap"],
            "injected_layer17_router_divergence_detected": l5_bad["router_top8"]["first_divergent_layer"],
        }

        # Layer 6 self-test: Behavioral needle check + repetition-collapse catcher
        l6_ok = run_layer6_smoke([
            {"id": "needle_en", "output": "Based on the prompt context, the secret vault code is ALPHA-7392 and Blackwell sm_120a uses warp-level mma.sync.", "must_contain": ["ALPHA-7392"]},
            {"id": "needle_zh", "output": "根据上文提示，核心密钥是 8842，RTX 5060 Ti 通过 TMA 和 Hadamard 旋转实现了高效推理。", "must_contain": ["8842"]},
        ])
        l6_bad = run_layer6_smoke([
            {"id": "collapse_loop", "output": "the model predicts the next token " * 8},
        ])
        summary["layers"]["L6_smoke"] = {
            "pass": (l6_ok["pass"] is True and l6_bad["pass"] is False),
            "clean_passed": l6_ok["passed_cases"],
            "collapse_caught": not l6_bad["pass"],
        }

    summary["overall_pass"] = all(bool(v.get("pass", False)) for v in summary["layers"].values())
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def _emit(obj: Dict[str, Any], json_out: Optional[str], as_json: bool) -> None:
    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    if as_json:
        print(json.dumps(obj, indent=2))
    else:
        status = "PASS" if obj.get("pass", obj.get("overall_pass", False)) else "FAIL"
        name = obj.get("name", "self-test")
        print(f"[{status}] verify_q4sm120 {name}")
        if obj.get("errors"):
            for e in obj["errors"][:15]:
                print(f"  ERROR: {e}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="verify_q4sm120.py", description="6-Layer Zero-Trust Verifier for .q4sm120")
    sub = p.add_subparsers(dest="subcmd", required=True)

    # Layer 1: contract
    s1 = sub.add_parser("contract", help="Layer 1: Binary contract, alignment, completeness, checksum & NaN/Inf gate")
    s1.add_argument("file", help="Path to .q4sm120 file")
    s1.add_argument("--expect-layers", default="auto", help="Expected canonical layer count: 4, 40, auto, or none")
    s1.add_argument("--engram", default=None, help="Optional .engram4k sidecar file to verify")
    s1.add_argument("--expected-crc32", default=None)
    s1.add_argument("--expected-sha256", default=None)
    s1.add_argument("--skip-checksums", action="store_true")
    s1.add_argument("--skip-nan-scan", action="store_true")
    s1.add_argument("--json", action="store_true")
    s1.add_argument("--json-out", default=None)

    # Layer 2: twin
    s2 = sub.add_parser("twin", help="Layer 2: Python <-> CUDA exact bitwise dequant twin & WHT invariants")
    s2.add_argument("--cuda-bin", default="build/verify_q4sm120_cuda", help="Path to compiled verify_q4sm120_cuda")
    s2.add_argument("--lock-file", default=DEFAULT_LOCK_FILE)
    s2.add_argument("--no-lock", action="store_true")
    s2.add_argument("--json", action="store_true")
    s2.add_argument("--json-out", default=None)

    # Layer 3: sqnr
    s3 = sub.add_parser("sqnr", help="Layer 3: Activation output SQNR & auto-promotion gate")
    s3.add_argument("--bundle-npz", required=True, help="NPZ with x_calib, w_orig(__name), w_q(__name), meta_json")
    s3.add_argument("--min-cos", type=float, default=0.990)
    s3.add_argument("--min-sqnr-db", type=float, default=18.0)
    s3.add_argument("--json", action="store_true")
    s3.add_argument("--json-out", default=None)

    # Layer 4: equiv
    s4 = sub.add_parser("equiv", help="Layer 4: Prefill(N) vs N*Decode(1) logits & 30L GDN state equivalence")
    s4.add_argument("--prefill-npz", required=True, help="NPZ with 'logits' [T,V] and optional 'gdn_states' [30,...]")
    s4.add_argument("--decode-npz", required=True, help="NPZ with 'logits' [T,V] and optional 'gdn_states' [30,...]")
    s4.add_argument("--min-cos", type=float, default=0.9999)
    s4.add_argument("--json", action="store_true")
    s4.add_argument("--json-out", default=None)

    # Layer 5: golden
    s5 = sub.add_parser("golden", help="Layer 5: Golden logits PPL + KL-divergence + 40L Router Overlap@8")
    s5.add_argument("--ref-npz", required=True, help="NPZ with 'logits' [T,V], optional 'target_ids' [T], 'router_top8' [L,T,8]")
    s5.add_argument("--ours-npz", required=True, help="NPZ with 'logits' [T,V], optional 'router_top8' [L,T,8]")
    s5.add_argument("--max-mean-kl", type=float, default=0.05)
    s5.add_argument("--max-rel-ppl-pct", type=float, default=5.0)
    s5.add_argument("--min-top1-pct", type=float, default=85.0)
    s5.add_argument("--min-router-overlap", type=float, default=0.75)
    s5.add_argument("--json", action="store_true")
    s5.add_argument("--json-out", default=None)

    # Layer 6: smoke
    s6 = sub.add_parser("smoke", help="Layer 6: Zero-temp behavioral & N-gram repetition-collapse gate")
    s6.add_argument("--cases-json", required=True, help="JSON list of {id, output, must_contain?, must_match_regex?}")
    s6.add_argument("--json", action="store_true")
    s6.add_argument("--json-out", default=None)

    # All-6 self-test
    st = sub.add_parser("self-test", help="Run end-to-end self-test across all 6 verification layers")
    st.add_argument("--cuda-bin", default="build/verify_q4sm120_cuda")
    st.add_argument("--lock-file", default=DEFAULT_LOCK_FILE)
    st.add_argument("--no-lock", action="store_true")
    st.add_argument("--real-file", default=None, help="Optional real .q4sm120 file to also validate under Layer 1")
    st.add_argument("--json", action="store_true")
    st.add_argument("--json-out", default=None)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.subcmd == "contract":
        res = run_layer1_contract(
            Path(args.file),
            expect_layers=args.expect_layers,
            engram_path=Path(args.engram) if args.engram else None,
            expected_crc32=args.expected_crc32,
            expected_sha256=args.expected_sha256,
            skip_checksums=args.skip_checksums,
            skip_nan_scan=args.skip_nan_scan,
        )
        _emit(res, args.json_out, args.json)
        return 0 if res["pass"] else 1

    if args.subcmd == "twin":
        res = run_layer2_twin(Path(args.cuda_bin), lock_file=None if args.no_lock else args.lock_file)
        _emit(res, args.json_out, args.json)
        return 0 if res["pass"] else 1

    if args.subcmd == "sqnr":
        res = run_layer3_sqnr_from_npz(Path(args.bundle_npz), min_cos=args.min_cos, min_sqnr_db=args.min_sqnr_db)
        _emit(res, args.json_out, args.json)
        return 0 if res["pass"] else 1

    if args.subcmd == "equiv":
        if _np is None:
            raise RuntimeError("numpy required for equiv .npz loading")
        p_z = _np.load(args.prefill_npz, allow_pickle=False)
        d_z = _np.load(args.decode_npz, allow_pickle=False)
        res = run_layer4_equiv(
            p_z["logits"], d_z["logits"],
            p_z["gdn_states"] if "gdn_states" in p_z else None,
            d_z["gdn_states"] if "gdn_states" in d_z else None,
            min_cos=args.min_cos,
        )
        _emit(res, args.json_out, args.json)
        return 0 if res["pass"] else 1

    if args.subcmd == "golden":
        if _np is None:
            raise RuntimeError("numpy required for golden .npz loading")
        r_z = _np.load(args.ref_npz, allow_pickle=False)
        o_z = _np.load(args.ours_npz, allow_pickle=False)
        r_r8 = _normalize_router_top8(r_z["router_top8"] if "router_top8" in r_z else (r_z["router_topk"] if "router_topk" in r_z else None))
        o_r8 = _normalize_router_top8(o_z["router_top8"] if "router_top8" in o_z else (o_z["router_topk"] if "router_topk" in o_z else None))
        if "target_log_probs" in r_z and "target_log_probs" in o_z:
            r_lp = r_z["top64_log_probs"] if "top64_log_probs" in r_z else r_z["top64_logits"]
            o_lp = o_z["top64_log_probs"] if "top64_log_probs" in o_z else o_z["top64_logits"]
            res = run_layer5_golden_compact(
                r_z["target_log_probs"].tolist(), o_z["target_log_probs"].tolist(),
                r_z["top64_ids"].tolist(), r_lp.tolist(),
                o_z["top64_ids"].tolist(), o_lp.tolist(),
                r_r8, o_r8,
                max_mean_kl=args.max_mean_kl,
                max_rel_ppl_pct=args.max_rel_ppl_pct,
                min_top1_pct=args.min_top1_pct,
                min_router_overlap=args.min_router_overlap,
            )
        else:
            res = run_layer5_golden(
                r_z["logits"].tolist(), o_z["logits"].tolist(),
                r_z["target_ids"].tolist() if "target_ids" in r_z else None,
                r_r8, o_r8,
                max_mean_kl=args.max_mean_kl,
                max_rel_ppl_pct=args.max_rel_ppl_pct,
                min_top1_pct=args.min_top1_pct,
                min_router_overlap=args.min_router_overlap,
            )
        _emit(res, args.json_out, args.json)
        return 0 if res["pass"] else 1

    if args.subcmd == "smoke":
        cases = json.loads(Path(args.cases_json).read_text(encoding="utf-8"))
        res = run_layer6_smoke(cases)
        _emit(res, args.json_out, args.json)
        return 0 if res["pass"] else 1

    if args.subcmd == "self-test":
        res = run_self_test(
            Path(args.cuda_bin),
            lock_file=None if args.no_lock else args.lock_file,
            real_file=Path(args.real_file) if args.real_file else None,
        )
        _emit(res, args.json_out, args.json)
        return 0 if res["overall_pass"] else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
