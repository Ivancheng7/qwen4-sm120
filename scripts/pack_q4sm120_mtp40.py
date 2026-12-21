#!/usr/bin/env python3
"""
pack_q4sm120_mtp40.py — Extract & Pack REAL Trained Qwen4-35B-A3B `blk.40` MTP Head
into a compact `.q4sm120` sidecar (`$QWEN4_MODEL_DIR/qwen4-35b-a3b.mtp40.q4sm120`).

Zero network download (< 20s): reads all 30 official `blk.40.*` tensors directly from
local `Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf` (where blk.40 is high-precision
Q4_K / BF16 / F32!), quantizes dense projections to NVFP4 and 256 routed experts to
WHT-64 `E8P_G64` (2.125 bpw -> 233.5 MiB total GPU arena <= 280 MiB; optional `hq2`
or `e8p_hq3down` via --expert-dtype), keeping Peak Host VmHWM < 1.5 GiB.
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

DTYPE_E8P_G64 = 7
_REPO_ROOT = Path(__file__).resolve().parents[1]
_MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", str(_REPO_ROOT / "models")))
_BENCH_DIR = Path(os.environ.get("QWEN4_BENCH_DIR", str(_REPO_ROOT.parent / "qwen4-sm120-bench")))


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack real trained blk.40 MTP head into .q4sm120 sidecar")
    ap.add_argument(
        "--gguf",
        type=str,
        default=str(
            _BENCH_DIR
            / "models"
            / "Qwen4-35B-A3B-UD-IQ2_XS"
            / "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"
        ),
    )
    ap.add_argument(
        "--out",
        type=str,
        default=str(_MODEL_DIR / "qwen4-35b-a3b.mtp40.q4sm120"),
    )
    ap.add_argument("--expert-dtype", type=str, default="e8p", choices=["e8p", "e8p_hq3down", "hq2"])
    ap.add_argument("--wht-block", type=int, default=64, choices=[32, 64])
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    scripts_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(scripts_dir))
    from pack_q4sm120 import (
        DTYPE_BF16,
        DTYPE_F32,
        DTYPE_HQ2_G32,
        DTYPE_HQ3_G32,
        DTYPE_NVFP4,
        Q4SM120_ALIGNMENT,
        Q4SM120_ENTRY_BYTES,
        Q4SM120_HEADER_BYTES,
        Q4SM120_MAGIC,
        Q4SM120_VERSION,
        SOURCE_LOCAL_GGUF,
        TFLAG_EXPERT_STACKED,
        TFLAG_GPU_RESIDENT,
        TFLAG_HADAMARD_K,
        GgufReader,
        Q4sm120Writer,
        align_up,
        compute_sqnr_cos,
        dequantize_hq2_g32,
        dequantize_hq3_g32,
        dequantize_nvfp4,
        get_host_ram_mib,
        quantize_hq2_g32,
        quantize_hq3_g32,
        quantize_nvfp4,
        wht_rotate_k,
    )
    from pack_q4sm120_v2_proto import dequantize_e8p_g64, get_e8p_v2_codebook, quantize_e8p_g64

    t0 = time.time()
    dev = torch.device(args.device)
    reader = GgufReader(args.gguf)
    print(f"[pack_q4sm120_mtp40] Extracting 30 real blk.40 MTP tensors from {args.gguf}")
    print(f"  out={args.out}, expert_dtype={args.expert_dtype}, wht_block={args.wht_block}, device={dev}")

    # num_layers = 1 (single MTP head layer, layer_id = 40)
    writer = Q4sm120Writer(
        out_path=args.out,
        max_tensors=64,
        num_layers=1,
        default_wht_block=args.wht_block,
        source_kind=SOURCE_LOCAL_GGUF,
    )

    sqnr_log = []

    def pack_dense(gguf_name: str, canon_name: str, target_dtype: int, check_sqnr: bool = False) -> None:
        arr = reader.read_tensor_f32(gguf_name)
        shape = arr.shape
        flags = TFLAG_GPU_RESIDENT
        if target_dtype == DTYPE_F32:
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
            writer.add_tensor(canon_name, DTYPE_F32, flags, 40, 0, 0, shape, 1.0, raw)
        elif target_dtype == DTYPE_BF16:
            t = torch.from_numpy(arr).to(torch.bfloat16)
            raw = t.view(torch.uint16).numpy().tobytes()
            writer.add_tensor(canon_name, DTYPE_BF16, flags, 40, 0, 0, shape, 1.0, raw)
        elif target_dtype == DTYPE_NVFP4:
            t_dev = torch.from_numpy(arr).to(device=dev, dtype=torch.float32)
            d_b, s_b, t_s = quantize_nvfp4(t_dev)
            if check_sqnr:
                rec = dequantize_nvfp4(d_b, s_b, t_s, shape, dev)
                sqnr, cos, mx = compute_sqnr_cos(t_dev, rec)
                sqnr_log.append((canon_name, "NVFP4", sqnr, cos, mx))
            writer.add_tensor(canon_name, DTYPE_NVFP4, flags, 40, 0, 16, shape, t_s, d_b, b"", s_b)
            del t_dev
        else:
            raise ValueError(target_dtype)
        del arr

    def pack_routed(gguf_name: str, canon_name: str, proj: str) -> None:
        info = reader.tensors[gguf_name]
        E, N, K = info["shape"]
        if args.expert_dtype == "hq2":
            dt = DTYPE_HQ2_G32
        elif args.expert_dtype == "e8p_hq3down" and proj == "down":
            dt = DTYPE_HQ3_G32
        else:
            dt = DTYPE_E8P_G64

        flags = TFLAG_EXPERT_STACKED | TFLAG_GPU_RESIDENT | TFLAG_HADAMARD_K
        if dt == DTYPE_E8P_G64:
            # Pass 1: find global max block rms across all 256 experts so tensor_scale is unified
            _, cb_f = get_e8p_v2_codebook(dev)
            cb_rms = float(cb_f.pow(2).mean().sqrt().item())
            max_rms = 0.0
            for e0 in range(0, E, 32):
                e1 = min(E, e0 + 32)
                arr = reader.read_tensor_f32(gguf_name, slice_e=(e0, e1))
                t = wht_rotate_k(torch.from_numpy(arr).to(dev), args.wht_block)
                mr = float(t.reshape(-1, 64).pow(2).mean(dim=-1).sqrt().max().item())
                max_rms = max(max_rms, mr)
                del arr, t
            global_ts = max((max_rms / cb_rms * 1.20) / 448.0, 1e-12)
            d_stride = N * (K // 4)
            a_stride = 0
            s_stride = N * (K // 64)
            rec = writer.add_tensor_streaming_start(
                canon_name, DTYPE_E8P_G64, flags, 40, args.wht_block, 64,
                (E, N, K), global_ts, E * d_stride, 0, E * s_stride,
            )
            # Quantize 16 experts at a time using fixed unified global_ts!
            c2 = (cb_f * cb_f).sum(dim=-1)
            bit_w = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.int32, device=dev)
            for e0 in range(0, E, 16):
                e1 = min(E, e0 + 16)
                arr = reader.read_tensor_f32(gguf_name, slice_e=(e0, e1))
                t_orig = torch.from_numpy(arr).to(dev)
                t_rot = wht_rotate_k(t_orig, args.wht_block)
                wg = t_rot.reshape(-1, 64)
                sub_rms = wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-7)
                best_err = torch.full((wg.shape[0],), float("inf"), device=dev)
                best_su8 = torch.zeros((wg.shape[0],), dtype=torch.uint8, device=dev)
                best_code = torch.zeros((wg.shape[0], 8), dtype=torch.uint16, device=dev)
                for alpha in (0.90, 0.96, 1.02, 1.08, 1.15):
                    s_raw = ((sub_rms / cb_rms) * alpha / global_ts).clamp(0.0, 448.0)
                    s_u8 = s_raw.to(torch.float8_e4m3fn).view(torch.uint8)
                    s_u8 = torch.where(s_u8 == 0x7F, torch.tensor(0x7E, dtype=torch.uint8, device=dev), s_u8)
                    s = s_u8.view(torch.float8_e4m3fn).float() * global_ts
                    safe_s = torch.where(s > 0.0, s, torch.ones_like(s))
                    x8 = torch.where(s > 0.0, wg / safe_s, torch.zeros_like(wg)).reshape(-1, 8)
                    neg_bits = (x8 < 0.0).to(torch.int32)
                    sgn = torch.where(x8 < 0.0, -1.0, 1.0)
                    idx = (c2.unsqueeze(0) - 2.0 * (x8.abs() @ cb_f.T)).argmin(dim=-1)
                    rec_w = (sgn * cb_f[idx]).reshape(-1, 64) * s
                    err = (wg - rec_w).pow(2).sum(dim=-1)
                    mask = err < best_err
                    smask = (neg_bits * bit_w).sum(dim=-1)
                    code = (idx.to(torch.int32) | (smask << 8)).to(torch.uint16).reshape(-1, 8)
                    best_err = torch.where(mask, err, best_err)
                    best_su8 = torch.where(mask, s_u8.squeeze(-1), best_su8)
                    best_code = torch.where(mask.unsqueeze(-1), code, best_code)
                zero_g = (wg.abs().amax(dim=-1) == 0.0)
                best_su8 = torch.where(zero_g, torch.zeros_like(best_su8), best_su8)
                d_b = best_code.cpu().numpy().tobytes()
                s_b = best_su8.cpu().numpy().tobytes()
                writer.write_at(rec["data_offset"] + e0 * d_stride, d_b)
                writer.write_at(rec["scale_offset"] + e0 * s_stride, s_b)
                if e0 == 0:
                    rec_r = dequantize_e8p_g64(d_b[: 4 * d_stride], s_b[: 4 * s_stride], global_ts, (4, N, K), dev)
                    sqnr, cos, mx = compute_sqnr_cos(t_orig[:4], wht_rotate_k(rec_r, args.wht_block))
                    sqnr_log.append((canon_name, "E8P_G64", sqnr, cos, mx))
                del arr, t_orig, t_rot, wg
        else:
            d_stride = N * (K // 4)
            a_stride = N * (K // 8) if dt == DTYPE_HQ3_G32 else 0
            s_stride = N * (K // 32) * 2
            rec = writer.add_tensor_streaming_start(
                canon_name, dt, flags, 40, args.wht_block, 32,
                (E, N, K), 1.0, E * d_stride, E * a_stride, E * s_stride,
            )
            for e0 in range(0, E, 16):
                e1 = min(E, e0 + 16)
                arr = reader.read_tensor_f32(gguf_name, slice_e=(e0, e1))
                t_orig = torch.from_numpy(arr).to(dev)
                t_rot = wht_rotate_k(t_orig, args.wht_block)
                if dt == DTYPE_HQ2_G32:
                    d_b, s_b, _ = quantize_hq2_g32(t_rot, fixed_tensor_scale=1.0)
                    writer.write_at(rec["data_offset"] + e0 * d_stride, d_b)
                    writer.write_at(rec["scale_offset"] + e0 * s_stride, s_b)
                    if e0 == 0:
                        rec_r = dequantize_hq2_g32(d_b[: 4 * d_stride], s_b[: 4 * s_stride], 1.0, (4, N, K), dev)
                        sqnr, cos, mx = compute_sqnr_cos(t_orig[:4], wht_rotate_k(rec_r, args.wht_block))
                        sqnr_log.append((canon_name, "HQ2_G32", sqnr, cos, mx))
                else:
                    lo_b, hi_b, s_b, _ = quantize_hq3_g32(t_rot, fixed_tensor_scale=1.0)
                    writer.write_at(rec["data_offset"] + e0 * d_stride, lo_b)
                    writer.write_at(rec["aux_offset"] + e0 * a_stride, hi_b)
                    writer.write_at(rec["scale_offset"] + e0 * s_stride, s_b)
                    if e0 == 0:
                        rec_r = dequantize_hq3_g32(lo_b[: 4 * d_stride], hi_b[: 4 * a_stride], s_b[: 4 * s_stride], 1.0, (4, N, K), dev)
                        sqnr, cos, mx = compute_sqnr_cos(t_orig[:4], wht_rotate_k(rec_r, args.wht_block))
                        sqnr_log.append((canon_name, "HQ3_G32", sqnr, cos, mx))
                del arr, t_orig, t_rot
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 1. MTP input/output HC fusion tensors (6)
    pack_dense("blk.40.nextn.enorm.weight",        "L40.mtp.enorm",          DTYPE_F32)
    pack_dense("blk.40.nextn.hnorm.weight",        "L40.mtp.hnorm",          DTYPE_F32)
    pack_dense("blk.40.nextn.eh_proj.weight",      "L40.mtp.eh_proj",        DTYPE_NVFP4, check_sqnr=True)
    pack_dense("blk.40.nextn.hc_head_norm.weight", "L40.mtp.output_hc.norm", DTYPE_F32)
    pack_dense("blk.40.nextn.hc_head_down.weight", "L40.mtp.output_hc.down", DTYPE_NVFP4)
    pack_dense("blk.40.nextn.hc_head_up.weight",   "L40.mtp.output_hc.up",   DTYPE_NVFP4)

    # 2. Layer-40 Hyper-Connections (6)
    pack_dense("blk.40.hc_attn_norm.weight",        "L40.hc_attn.norm",        DTYPE_F32)
    pack_dense("blk.40.hc_attn_down_inject.weight", "L40.hc_attn.down_inject", DTYPE_NVFP4)
    pack_dense("blk.40.hc_attn_up.weight",          "L40.hc_attn.up",          DTYPE_NVFP4)
    pack_dense("blk.40.hc_ffn_norm.weight",         "L40.hc_ffn.norm",         DTYPE_F32)
    pack_dense("blk.40.hc_ffn_down_inject.weight",  "L40.hc_ffn.down_inject",  DTYPE_NVFP4)
    pack_dense("blk.40.hc_ffn_up.weight",           "L40.hc_ffn.up",           DTYPE_NVFP4)

    # 3. Layer-40 QSA Full Attention (10)
    pack_dense("blk.40.attn_q.weight",          "L40.qsa.q_proj",         DTYPE_NVFP4, check_sqnr=True)
    pack_dense("blk.40.attn_k.weight",          "L40.qsa.k_proj",         DTYPE_NVFP4)
    pack_dense("blk.40.attn_v.weight",          "L40.qsa.v_proj",         DTYPE_NVFP4)
    pack_dense("blk.40.attn_output.weight",     "L40.qsa.o_proj",         DTYPE_NVFP4, check_sqnr=True)
    pack_dense("blk.40.attn_q_norm.weight",     "L40.qsa.q_norm",         DTYPE_F32)
    pack_dense("blk.40.attn_k_norm.weight",     "L40.qsa.k_norm",         DTYPE_F32)
    pack_dense("blk.40.indexer.q_proj.weight",  "L40.qsa.indexer_q_proj", DTYPE_NVFP4)
    pack_dense("blk.40.indexer.k_proj.weight",  "L40.qsa.indexer_k_proj", DTYPE_BF16)
    pack_dense("blk.40.indexer.q_norm.weight",  "L40.qsa.indexer_q_norm", DTYPE_F32)
    pack_dense("blk.40.indexer.k_norm.weight",  "L40.qsa.indexer_k_norm", DTYPE_F32)

    # 4. Layer-40 MoE Router + Shared + Routed Experts (8)
    pack_dense("blk.40.ffn_gate_inp.weight",       "L40.moe.router",          DTYPE_BF16)
    pack_dense("blk.40.ffn_gate_inp_shexp.weight", "L40.moe.shared_gate_inp", DTYPE_F32)
    pack_dense("blk.40.ffn_gate_shexp.weight",     "L40.moe.shared.gate",     DTYPE_NVFP4)
    pack_dense("blk.40.ffn_up_shexp.weight",       "L40.moe.shared.up",       DTYPE_NVFP4)
    pack_dense("blk.40.ffn_down_shexp.weight",     "L40.moe.shared.down",     DTYPE_NVFP4)

    pack_routed("blk.40.ffn_gate_exps.weight", "L40.moe.routed.gate", "gate")
    pack_routed("blk.40.ffn_up_exps.weight",   "L40.moe.routed.up",   "up")
    pack_routed("blk.40.ffn_down_exps.weight", "L40.moe.routed.down", "down")

    assert len(writer.entries) == 30, f"Expected 30 blk.40 tensors, got {len(writer.entries)}"
    total_bytes, sha = writer.finalize(write_sha256=True)
    rss, hwm = get_host_ram_mib()

    # Self-verify binary layout, 4096 B alignment, 0 overlaps, 0 NaN/Inf
    p = Path(args.out)
    with open(p, "rb") as f:
        hdr = struct.unpack("<8s4I4Q20I3fI", f.read(Q4SM120_HEADER_BYTES)[:152])
        assert hdr[0] == Q4SM120_MAGIC and hdr[1] == Q4SM120_VERSION
        assert hdr[3] == 30 and hdr[7] == p.stat().st_size
        f.seek(hdr[5])
        raw_tbl = f.read(30 * Q4SM120_ENTRY_BYTES)
        ranges = []
        for i in range(30):
            u = struct.unpack("<128s2Ii3I4IfI6Q", raw_tbl[i * 256 : i * 256 + 224])
            nm = u[0].split(b"\x00", 1)[0].decode()
            dt, ts = u[1], u[11]
            assert math.isfinite(ts) and ts > 0.0
            for off, ln in [(u[13], u[14]), (u[15], u[16]), (u[17], u[18])]:
                if ln > 0:
                    assert off % Q4SM120_ALIGNMENT == 0
                    ranges.append((off, off + align_up(ln), nm))
            if dt == DTYPE_F32:
                f.seek(u[13])
                assert np.isfinite(np.frombuffer(f.read(u[14]), dtype=np.float32)).all(), f"NaN in {nm}"
            elif dt in (DTYPE_NVFP4, DTYPE_E8P_G64) and u[18] > 0:
                f.seek(u[17])
                sc = np.frombuffer(f.read(u[18]), dtype=np.uint8)
                assert not ((sc == 0x7F).any() or (sc == 0xFF).any()), f"NaN UE4M3 scale in {nm}"
        ranges.sort()
        for i in range(1, len(ranges)):
            assert ranges[i - 1][1] <= ranges[i][0], f"Overlap: {ranges[i-1]} vs {ranges[i]}"

    print(f"\n[DONE & VERIFIED] {args.out}")
    print(f"  Tensors     : 30 canonical blk.40 MTP tensors (layer_id=40, all 4 KiB aligned, 0 overlaps, 0 NaN/Inf)")
    print(f"  File size   : {total_bytes / (1024**2):.2f} MiB ({total_bytes:,} B)")
    print(f"  GPU arena   : {writer.gpu_arena_bytes / (1024**2):.2f} MiB ({writer.gpu_arena_bytes:,} B)")
    print(f"  SHA-256     : {sha}")
    print(f"  Elapsed     : {time.time()-t0:.2f}s | Peak Host VmHWM={hwm:.1f} MiB")
    print("  Sampled SQNR / Cosine:")
    for nm, dt_s, sq, cs, mx in sqnr_log:
        print(f"    {nm:24s} ({dt_s:7s}): SQNR={sq:6.3f} dB | cos={cs:.6f} | max_abs={mx:.5f}")


if __name__ == "__main__":
    main()
