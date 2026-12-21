#!/usr/bin/env python3
"""
pack_q4sm120_v2_proto.py — .q4sm120 v2 Prototype Quantizer & Analyzer
(2 KB SMEM E8P_G64 Clean-Room 8-D Sign-Symmetric VQ 2.125 bpw + WHT-64 + blk.40 Real MTP VRAM Math)

Evaluates E8P_G64 (2.125 bpw exact: 16-bit E8P index per 8 weights + 8-bit UE4M3
scale per 64-element WHT-64 block) against v1 HQ2_G32 (2.500 bpw) on REAL Qwen4-35B-A3B
routed experts, computes exact 40L VRAM reallocation math (including real trained
blk.40 MTP head), and exports a binary fixture for CUDA cross-verification.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import math
import os
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

# Exact 2,048-byte clean-room MIT E8P_G64 8-D VQ codebook (256 x 8 uint8 in [12..127])
# Generated deterministically by `python3 scripts/gen_e8p_codebook.py` (QuIP#-inspired, MIT)
# Bit-identical to kernels/q4sm120_e8p_v2.cuh (SHA-256: e5eeb02907db1c7aa13dd19efb0e391cb3c7bff59ccfa744a05611cbc998a1bf)
_E8P_V2_CB_B64 = (
    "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"
)

EXPECTED_CB_SHA256 = "e5eeb02907db1c7aa13dd19efb0e391cb3c7bff59ccfa744a05611cbc998a1bf"


def get_e8p_v2_codebook(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    raw = zlib.decompress(base64.b64decode(_E8P_V2_CB_B64))
    assert len(raw) == 2048 and hashlib.sha256(raw).hexdigest() == EXPECTED_CB_SHA256
    cb_u8 = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).reshape(256, 8).to(device)
    cb_f32 = cb_u8.float() / 127.0
    return cb_u8, cb_f32


@torch.no_grad()
def quantize_e8p_g64(w_rot: torch.Tensor) -> Tuple[bytes, bytes, float]:
    """
    Quantize WHT-64 rotated FP32 tensor [..., K] (K % 64 == 0) into .q4sm120 v2 E8P_G64 (2.125 bpw):
      - data   : [rows, K/8]  uint16 (lo byte = abs_idx 0..255, hi byte = 8 sign bits)
      - scales : [rows, K/64] uint8  UE4M3 (positive float8_e4m3fn)
      - tensor_scale : FP32 global scale
    """
    dev = w_rot.device
    K = w_rot.shape[-1]
    assert K % 64 == 0, f"E8P_G64 requires K % 64 == 0, got {K}"
    _, cb_f = get_e8p_v2_codebook(dev)
    cb_rms = float(cb_f.pow(2).mean().sqrt().item())
    c2 = (cb_f * cb_f).sum(dim=-1)  # [256]

    w2d = w_rot.reshape(-1, K).float()
    rows = w2d.shape[0]
    wg = w2d.reshape(-1, 64)
    rms = wg.pow(2).mean(dim=-1, keepdim=True).sqrt()
    max_s = float((rms.max() / cb_rms * 1.20).item())
    if max_s == 0.0 or not math.isfinite(max_s):
        return bytes(rows * (K // 4)), bytes(rows * (K // 64)), 1.0
    t_scale = max(max_s / 448.0, 1e-12)

    chunk_g = 65536
    data_chunks = []
    scale_chunks = []

    for g0 in range(0, wg.shape[0], chunk_g):
        sub = wg[g0 : g0 + chunk_g]  # [G, 64]
        sub_rms = rms[g0 : g0 + chunk_g].clamp(min=1e-7)
        best_err = torch.full((sub.shape[0],), float("inf"), device=dev)
        best_su8 = torch.zeros((sub.shape[0],), dtype=torch.uint8, device=dev)
        best_code = torch.zeros((sub.shape[0], 8), dtype=torch.uint16, device=dev)

        for alpha in (0.90, 0.96, 1.02, 1.08, 1.15):
            s_raw = ((sub_rms / cb_rms) * alpha / t_scale).clamp(0.0, 448.0)
            s_u8 = s_raw.to(torch.float8_e4m3fn).view(torch.uint8)
            s_u8 = torch.where(s_u8 == 0x7F, torch.tensor(0x7E, dtype=torch.uint8, device=dev), s_u8)
            s = s_u8.view(torch.float8_e4m3fn).float() * t_scale
            safe_s = torch.where(s > 0.0, s, torch.ones_like(s))
            x8 = torch.where(s > 0.0, sub / safe_s, torch.zeros_like(sub)).reshape(-1, 8)
            neg_bits = (x8 < 0.0).to(torch.int32)  # [G*8, 8]
            sgn = torch.where(x8 < 0.0, -1.0, 1.0)
            idx = (c2.unsqueeze(0) - 2.0 * (x8.abs() @ cb_f.T)).argmin(dim=-1)  # [G*8]
            rec = (sgn * cb_f[idx]).reshape(-1, 64) * s
            err = (sub - rec).pow(2).sum(dim=-1)
            mask = err < best_err

            # Pack uint16 code: lo8 = abs_idx, hi8 = sign_mask
            bit_w = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.int32, device=dev)
            smask = (neg_bits * bit_w).sum(dim=-1)  # [G*8]
            code = (idx.to(torch.int32) | (smask << 8)).to(torch.uint16).reshape(-1, 8)

            best_err = torch.where(mask, err, best_err)
            best_su8 = torch.where(mask, s_u8.squeeze(-1), best_su8)
            best_code = torch.where(mask.unsqueeze(-1), code, best_code)

        zero_g = (sub.abs().amax(dim=-1) == 0.0)
        best_su8 = torch.where(zero_g, torch.zeros_like(best_su8), best_su8)
        data_chunks.append(best_code.cpu().numpy().tobytes())
        scale_chunks.append(best_su8.cpu().numpy().tobytes())

    return b"".join(data_chunks), b"".join(scale_chunks), float(t_scale)


@torch.no_grad()
def dequantize_e8p_g64(
    data_b: bytes, scale_b: bytes, tensor_scale: float, shape: Tuple[int, ...], device: torch.device
) -> torch.Tensor:
    _, cb_f = get_e8p_v2_codebook(device)
    K = shape[-1]
    rows = int(math.prod(shape[:-1]))
    codes = torch.from_numpy(np.frombuffer(data_b, dtype=np.uint16).astype(np.int32)).to(device).reshape(-1)
    abs_idx = (codes & 0xFF).long()
    smask = (codes >> 8).long()
    bits = ((smask.unsqueeze(-1) >> torch.arange(8, device=device)) & 1)
    sgn = torch.where(bits != 0, -1.0, 1.0)
    vals = (sgn * cb_f[abs_idx]).reshape(rows, K // 64, 64)
    s_u8 = torch.from_numpy(np.frombuffer(scale_b, dtype=np.uint8).copy()).to(device).reshape(rows, K // 64, 1)
    s_f32 = s_u8.view(torch.float8_e4m3fn).float() * float(tensor_scale)
    return (vals * s_f32).reshape(shape)


def print_vram_reallocation_math() -> None:
    print("\n=== 40-Layer + blk.40 Real MTP VRAM Reallocation Math (16 GB RTX 5060 Ti, <= 12.8 GiB Cap) ===")
    dense_40l_mib = 1286.0  # 1.256 GiB non-routed GPU-resident (verified in v1)
    blk40_dense_mib = 29.5  # QSA + HC + shared + eh_proj + hc_head in NVFP4/BF16/F32
    mat_hq2_mib = 80.0      # 268.435M * 2.500 / 8 = 80.00 MiB/matrix (240 MiB/layer)
    mat_hq3_mib = 112.0     # 268.435M * 3.500 / 8 = 112.00 MiB/matrix (336 MiB/layer)
    mat_e8p_mib = 68.0      # 268.435M * 2.125 / 8 = 68.00 MiB/matrix (204 MiB/layer)

    v1_hq2_all = dense_40l_mib + 120 * mat_hq2_mib
    v2_e8p_all = dense_40l_mib + 120 * mat_e8p_mib
    v1_mixed = dense_40l_mib + 56 * mat_hq3_mib + 64 * mat_hq2_mib

    # v2 Option A: Same 56 HQ3 mats + 64 E8P mats + REAL blk.40 MTP head (3 E8P mats + 29.5 MiB dense = 233.5 MiB)
    blk40_e8p_mib = blk40_dense_mib + 3 * mat_e8p_mib
    v2_opt_a = dense_40l_mib + 56 * mat_hq3_mib + 64 * mat_e8p_mib + blk40_e8p_mib
    # v2 Option B: Reinvest remaining savings to promote +12 MORE middle-layer expert matrices (68/120 HQ3!) + blk.40 MTP!
    v2_opt_b = dense_40l_mib + 68 * mat_hq3_mib + 52 * mat_e8p_mib + blk40_e8p_mib
    # v2 Option C: Max quality inside 12.80 GiB cap (+21 MORE HQ3 = 77/120 HQ3 = 64% of all routed experts in 3.5 bpw + blk.40 MTP!)
    v2_opt_c = dense_40l_mib + 77 * mat_hq3_mib + 43 * mat_e8p_mib + blk40_e8p_mib

    rows = [
        ("v1 Pure HQ2_G32 (40L, no MTP)", v1_hq2_all, "120 HQ2"),
        ("v2 Pure E8P_G64 (40L, no MTP)", v2_e8p_all, f"120 E8P (-{(v1_hq2_all - v2_e8p_all)/1024:.3f} GiB!)"),
        ("v1 Mixed (56 HQ3 + 64 HQ2, no MTP)", v1_mixed, "56 HQ3 + 64 HQ2"),
        ("v2-A: v1 Mixed -> E8P + Real blk.40 MTP", v2_opt_a, f"56 HQ3 + 64 E8P + blk.40 ({blk40_e8p_mib:.1f} MiB)"),
        ("v2-B: Budget-Matched +12 HQ3 + blk.40 MTP", v2_opt_b, "68 HQ3 + 52 E8P + blk.40"),
        ("v2-C: Max Quality <=12.8 GiB + blk.40 MTP", v2_opt_c, "77 HQ3 (64%!) + 43 E8P + blk.40"),
    ]
    for label, mib, note in rows:
        gib = mib / 1024.0
        free = 15.928 - gib
        print(f"  {label:43s}: {gib:6.3f} GiB ({free:5.2f} GiB free) | {note}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    bench_dir = Path(os.environ.get("QWEN4_BENCH_DIR", str(repo_root.parent / "qwen4-sm120-bench")))
    ap = argparse.ArgumentParser(description=".q4sm120 v2 E8P_G64 (2.125 bpw) Prototype Quantizer & Analyzer")
    ap.add_argument(
        "--gguf",
        type=str,
        default=str(
            bench_dir
            / "models"
            / "Qwen4-35B-A3B-UD-IQ2_XS"
            / "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"
        ),
    )
    ap.add_argument("--num-experts", type=int, default=8, help="Number of real blk.40 Q4_K experts to evaluate/export")
    ap.add_argument("--export-fixture", type=str, default="/tmp/e8p_v2_real_fixture.bin")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from pack_q4sm120 import GgufReader, compute_sqnr_cos, dequantize_hq2_g32, quantize_hq2_g32, wht_rotate_k

    dev = torch.device(args.device)
    reader = GgufReader(args.gguf)
    E = args.num_experts
    print(f"[pack_q4sm120_v2_proto] Loading {E} real Q4_K Qwen4-35B-A3B experts (blk.40) on {dev}...")

    w_gate = torch.from_numpy(reader.read_tensor_f32("blk.40.ffn_gate_exps.weight", slice_e=(0, E))).to(dev)
    w_up = torch.from_numpy(reader.read_tensor_f32("blk.40.ffn_up_exps.weight", slice_e=(0, E))).to(dev)
    w_down = torch.from_numpy(reader.read_tensor_f32("blk.40.ffn_down_exps.weight", slice_e=(0, E))).to(dev)

    print("\n=== Real Qwen4-35B-A3B (blk.40 Q4_K) SQNR & Cosine: HQ2_G32 (2.500 bpw) vs E8P_G64 (2.125 bpw) ===")
    print(f"  {'Projection':16s} {'HQ2 SQNR':>10s} {'HQ2 Cos':>10s} {'E8P SQNR':>10s} {'Delta dB':>10s} {'E8P Cos':>10s} {'E8P Max':>10s}")

    packed_e8p = {}
    packed_hq2 = {}
    for pname, W in [("gate", w_gate), ("up", w_up), ("down", w_down)]:
        t0 = time.time()
        wr = wht_rotate_k(W, 64)
        hq_d, hq_s, hq_ts = quantize_hq2_g32(wr, fixed_tensor_scale=1.0)
        hq_rec = wht_rotate_k(dequantize_hq2_g32(hq_d, hq_s, hq_ts, W.shape, dev), 64)
        sq0, c0, _ = compute_sqnr_cos(W, hq_rec)

        e8_d, e8_s, e8_ts = quantize_e8p_g64(wr)
        e8_rec_rot = dequantize_e8p_g64(e8_d, e8_s, e8_ts, W.shape, dev)
        e8_rec = wht_rotate_k(e8_rec_rot, 64)
        sq1, c1, mx1 = compute_sqnr_cos(W, e8_rec)
        print(f"  {pname:16s} {sq0:9.3f}dB {c0:10.6f} {sq1:9.3f}dB {sq1-sq0:+9.3f}dB {c1:10.6f} {mx1:10.5f}  ({time.time()-t0:.2f}s)")
        packed_e8p[pname] = (e8_d, e8_s, e8_ts, e8_rec_rot.cpu().numpy().astype(np.float32))
        packed_hq2[pname] = (hq_d, hq_s)

    print_vram_reallocation_math()

    if args.export_fixture:
        out_p = Path(args.export_fixture)
        with open(out_p, "wb") as f:
            # Header: magic(8s), E(I), H(I), Im(I), gate_ts(f), up_ts(f), down_ts(f)
            f.write(
                struct.pack(
                    "<8s3I3f",
                    b"E8PV2FX\x00",
                    E,
                    2048,
                    512,
                    packed_e8p["gate"][2],
                    packed_e8p["up"][2],
                    packed_e8p["down"][2],
                )
            )
            for pname in ("gate", "up", "down"):
                f.write(packed_e8p[pname][0])
                f.write(packed_e8p[pname][1])
            for pname in ("gate", "up", "down"):
                f.write(packed_hq2[pname][0])
                f.write(packed_hq2[pname][1])
            # Also store FP32 reference dequant of expert 0 gate (for bit-exact Py<->CUDA dequant check!)
            f.write(packed_e8p["gate"][3][0].tobytes())
        print(f"\n[EXPORT] Wrote real Qwen4 CUDA verification fixture: {out_p} ({out_p.stat().st_size/(1024**2):.2f} MiB)")


if __name__ == "__main__":
    main()
