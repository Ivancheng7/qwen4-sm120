#!/usr/bin/env python3
"""
make_smoke_q4sm120.py — Zero-Download Tiny Synthetic `.q4sm120` + `.engram4k` Generator

Creates a < 2 MiB canonical 4-layer `.q4sm120` binary fixture (plus `.crc32`, `.sha256`,
and `.engram4k` sidecar) using pure Python stdlib so any fresh cloner can run
`verify/verify_q4sm120.py contract` (and `twin` on an SM120a GPU) in ~2 seconds
without downloading the 38 GB Qwen4-35B-A3B checkpoint.

Usage:
  python3 scripts/make_smoke_q4sm120.py --out /tmp/smoke_tiny.q4sm120 --verify
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "verify"))

from verify_q4sm120 import (  # noqa: E402
    DTYPE_F32,
    DTYPE_HQ2_G32,
    DTYPE_HQ3_G32,
    DTYPE_NVFP4,
    Q4SM120_ENGRAM_MAGIC,
    TFLAG_EXPERT_STACKED,
    TFLAG_GPU_RESIDENT,
    TFLAG_HADAMARD_K,
    TFLAG_HOST_ONLY,
    _ENGRAM_FMT,
    _f32_to_f16_bits,
    _stream_file_checksums,
    expected_plane_bytes,
    expected_qwen4_canonical_tensors,
    run_layer1_contract,
    run_layer2_twin,
    write_mini_q4sm120,
)


def build_smoke_fixture(out_path: Path, engram_path: Optional[Path] = None) -> Dict[str, object]:
    """Synthesize a compact (~1.1 MiB) canonical 4-layer Qwen4 `.q4sm120` + `.engram4k`."""
    hdr_ov = {
        "num_layers": 4,
        "hidden_size": 64,
        "num_experts": 2,
        "top_k": 2,
        "moe_intermediate": 64,
        "shared_intermediate": 64,
        "full_attn_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 64,
        "qsa_hq": 4,
        "qsa_hkv": 2,
        "qsa_head_dim": 64,
        "gdn_hk": 4,
        "gdn_hv": 8,
        "gdn_head_dim": 64,
        "gdn_conv_k": 4,
        "ple_layer_id": 1,
        "ple_heads": 4,
        "vocab_size": 128,
        "default_wht_block": 64,
    }
    exp_map = expected_qwen4_canonical_tensors(hdr_ov, num_layers_override=4)
    synth_tensors: List[Dict[str, object]] = []
    for nm, (il, sh) in sorted(exp_map.items()):
        ndim = len(sh)
        if ".moe.routed." in nm:
            dt = DTYPE_HQ3_G32 if nm.endswith(".down") else DTYPE_HQ2_G32
            flags = TFLAG_GPU_RESIDENT | TFLAG_HADAMARD_K | TFLAG_EXPERT_STACKED
            d_sz, a_sz, s_sz = expected_plane_bytes(dt, ndim, sh)
            sc_bytes = struct.pack("<H", _f32_to_f16_bits(0.25)) * (s_sz // 2)
            synth_tensors.append({
                "name": nm,
                "dtype": dt,
                "flags": flags,
                "layer_id": il,
                "wht_block": 64,
                "group_size": 32,
                "ndim": ndim,
                "shape": list(sh),
                "tensor_scale": 1.0,
                "data": b"\x55" * d_sz,
                "aux": b"\xAA" * a_sz,
                "scale": sc_bytes,
            })
        elif ndim == 2 and sh[1] >= 16 and (sh[1] % 16 == 0) and not nm.endswith(".conv1d"):
            dt = DTYPE_NVFP4
            flags = TFLAG_HOST_ONLY if nm == "embed_tokens.weight" else TFLAG_GPU_RESIDENT
            d_sz, _, s_sz = expected_plane_bytes(dt, ndim, sh)
            synth_tensors.append({
                "name": nm,
                "dtype": dt,
                "flags": flags,
                "layer_id": il,
                "wht_block": 0,
                "group_size": 16,
                "ndim": ndim,
                "shape": list(sh),
                "tensor_scale": 1.0,
                "data": b"\x21" * d_sz,
                "scale": b"\x38" * s_sz,
            })
        else:
            dt = DTYPE_F32
            d_sz, _, _ = expected_plane_bytes(dt, ndim, sh)
            synth_tensors.append({
                "name": nm,
                "dtype": dt,
                "flags": TFLAG_GPU_RESIDENT,
                "layer_id": il,
                "wht_block": 0,
                "group_size": 0,
                "ndim": ndim,
                "shape": list(sh),
                "tensor_scale": 1.0,
                "data": struct.pack("<f", 0.5) * (d_sz // 4),
            })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_mini_q4sm120(out_path, synth_tensors, hdr_overrides=hdr_ov)
    crc_hex, sha_hex = _stream_file_checksums(out_path)
    Path(str(out_path) + ".crc32").write_text(f"{crc_hex}  {out_path.name}\n", encoding="utf-8")
    Path(str(out_path) + ".sha256").write_text(f"{sha_hex}  {out_path.name}\n", encoding="utf-8")

    eng_size = 0
    if engram_path is not None:
        engram_path.parent.mkdir(parents=True, exist_ok=True)
        eng_payload = b"\x00" * 8192
        eng_hdr = struct.pack(
            _ENGRAM_FMT,
            Q4SM120_ENGRAM_MAGIC,
            1,
            4096,
            16,
            128,
            DTYPE_NVFP4,
            72,
            64,
            4,
            4096,
            len(eng_payload),
        )
        engram_path.write_bytes(eng_hdr + b"\x00" * (4096 - len(eng_hdr)) + eng_payload)
        eng_size = engram_path.stat().st_size

    return {
        "model_path": str(out_path),
        "model_bytes": out_path.stat().st_size,
        "engram_path": str(engram_path) if engram_path else None,
        "engram_bytes": eng_size,
        "num_tensors": len(synth_tensors),
        "crc32": crc_hex,
        "sha256": sha_hex,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate a tiny (<2 MiB) synthetic canonical 4-layer .q4sm120 fixture for zero-download smoke tests"
    )
    ap.add_argument("--out", default="/tmp/smoke_tiny.q4sm120", help="Output .q4sm120 file path")
    ap.add_argument("--engram-out", default="/tmp/smoke_tiny.engram4k", help="Output .engram4k sidecar path")
    ap.add_argument("--no-engram", action="store_true", help="Skip generating the companion .engram4k sidecar")
    ap.add_argument("--verify", action="store_true", help="Immediately run L1 contract check (and L2 twin if CUDA binary exists)")
    ap.add_argument(
        "--cuda-twin-bin",
        default=str(REPO_ROOT / "build" / "verify_q4sm120_cuda"),
        help="Optional compiled verify_q4sm120_cuda binary for L2 bitwise twin verification",
    )
    args = ap.parse_args(argv)

    out_path = Path(args.out)
    eng_path = None if args.no_engram else Path(args.engram_out)
    info = build_smoke_fixture(out_path, eng_path)
    print(
        f"[make_smoke_q4sm120] Generated {info['model_path']} "
        f"({int(info['model_bytes']) / 1024.0:.1f} KiB, {info['num_tensors']} canonical 4L tensors, sha256={str(info['sha256'])[:12]}...)"
    )
    if eng_path is not None:
        print(f"[make_smoke_q4sm120] Generated {eng_path} ({int(info['engram_bytes']) / 1024.0:.1f} KiB)")

    if args.verify:
        l1 = run_layer1_contract(out_path, expect_layers="4", engram_path=eng_path)
        print(
            f"[make_smoke_q4sm120] L1 contract: {'PASS' if l1['pass'] else 'FAIL'} "
            f"(tensors={l1['num_tensors']}, overlaps={l1['overlaps']}, nan_inf={l1['nan_inf_hits']})"
        )
        if not l1["pass"]:
            for err in l1["errors"]:
                print(f"  ERR: {err}", file=sys.stderr)
            return 1
        cuda_bin = Path(args.cuda_twin_bin)
        if cuda_bin.is_file():
            l2 = run_layer2_twin(cuda_bin, lock_file="/tmp/gpu_5060ti.lock")
            print(f"[make_smoke_q4sm120] L2 CUDA bitwise twin: {'PASS' if l2['pass'] else 'FAIL'}")
            if not l2["pass"]:
                return 1
        else:
            print(f"[make_smoke_q4sm120] L2 CUDA twin skipped ({cuda_bin} not built yet; build with CMake to run L2).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
