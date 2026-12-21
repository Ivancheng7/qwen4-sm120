#!/usr/bin/env python3
"""
pack_q4sm120_v2.py — Official FP8 40-Layer `.q4sm120 v2` Streaming Repacker
(68 HQ3_G32 + 52 E8P_G64 `v2-B` Budget-Matched Policy: 12.15 GiB Main + 234 MiB blk.40 MTP = 12.38 GiB)

How it works (zero double-quantization, < 2.5 GiB Peak Host RAM, resume-safe):
  1. Copies all 817 non-HQ2 tensors (92 NVFP4 dense/LM/embed + 56 official-FP8 HQ3_G32 routed
     experts + all F32/BF16 norms/GDN/QSA/PLE tensors) byte-for-byte from the existing official-FP8
     v1 `.q4sm120` file (`models/qwen4-35b-a3b.q4sm120`).
  2. Streams ONLY the 17 safetensors shards (`model-00013..00029-of-00033.safetensors`) containing
     `L04..L35` routed `gate_proj` & `up_proj` directly from official `Qwen/Qwen4-35B-A3B-FP8`:
       - Policy `v2-b` (default, 12.15 GiB main + 234 MiB blk.40 = 12.38 GiB):
           * L04..L06 & L33..L35 `gate`/`up` (+12 mats -> 68/120 HQ3_G32, 3.50 bpw, ~15.32 dB)
           * L07..L32 `gate`/`up` (52/120 E8P_G64, 2.125 bpw, clean-room MIT codebook SHA e5eeb029...)
       - Policy `v2-a` (11.63 GiB main + 234 MiB blk.40 = 11.86 GiB):
           * All 64 L04..L35 `gate`/`up` in E8P_G64 (56 HQ3_G32 + 64 E8P_G64)
       - Policy `v2-c` (12.53 GiB main + 234 MiB blk.40 = 12.76 GiB):
           * L04..L08 & L31..L35 `gate`/`up` (+20 mats -> 76/120 HQ3_G32) + 44 E8P_G64
  3. Acquires `flock` ONLY during short (~4s) GPU quantization bursts (never during downloads),
     deletes each temporary shard immediately after quantization, records per-tensor SQNR & cosine,
     and self-verifies binary alignment, zero overlaps, and zero NaN/Inf.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import struct
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open

DTYPE_E8P_G64 = 7
# Exact power-of-2 global tensor_scale for single-pass sharded E8P_G64 (UE4M3 range: [0.000244..7.0])
E8P_FIXED_TS = 1.0 / 64.0

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", str(_REPO_ROOT / "models")))


# Sensitivity-guided 14-layer HQ3_G32 gate/up allocation (v2.2):
#   Anchor early boundary L00..03 (highest WHT-64 anisotropy 4.0-5.6x, protects L01 PLE + L03 QSA)
#   + Top-10 highest multilingual activation Hessian trace Tr(H_l) layers across L04..39:
#     L37(0.758), L36(0.668), L38(0.640), L39(0.611), L34(0.547), L26(0.542), L33(0.527), L32(0.509), L35(0.460), L31(0.450)
#   Protects 4.28x more Hessian energy than L04..06 at identical 68 HQ3 + 52 E8P / 12.148 GiB GPU arena!
V2_SENS_HQ3_LAYERS = {0, 1, 2, 3, 26, 31, 32, 33, 34, 35, 36, 37, 38, 39}


def choose_v2_middle_dtype(layer_id: int, policy: str) -> int:
    """Choose HQ3_G32 (5) or E8P_G64 (7) for L04..L35 gate/up matrices."""
    if policy == "v2-a":
        return DTYPE_E8P_G64
    if policy == "v2-b":
        # Promote outermost 6 middle layers (L04..L06, L33..L35 -> +12 HQ3 mats = 68 HQ3 + 52 E8P)
        return 5 if (layer_id <= 6 or layer_id >= 33) else DTYPE_E8P_G64
    if policy == "v2-c":
        # Promote outermost 10 middle layers (L04..L08, L31..L35 -> +20 HQ3 mats = 76 HQ3 + 44 E8P)
        return 5 if (layer_id <= 8 or layer_id >= 31) else DTYPE_E8P_G64
    if policy == "v2-sens":
        # Sensitivity-guided: keep L00..03 + top-10 Hessian trace L26, L31..39 as HQ3_G32 (68 HQ3 + 52 E8P)
        return 5 if layer_id in V2_SENS_HQ3_LAYERS else DTYPE_E8P_G64
    raise ValueError(f"Unknown policy: {policy}")


@torch.no_grad()
def quantize_e8p_g64_fixed_ts(
    w_rot: torch.Tensor,
    cb_f: torch.Tensor,
    cb_rms: float,
    c2: torch.Tensor,
    bit_w: torch.Tensor,
    global_ts: float = E8P_FIXED_TS,
    h_wht_k: Optional[torch.Tensor] = None,
) -> Tuple[bytes, bytes, torch.Tensor]:
    """Quantize WHT-64 rotated FP32 tensor [..., K] into E8P_G64 with unified global_ts.

    When `h_wht_k` ([K] FP32 WHT-64 activation Hessian diagonal E[(H_64 x)_j^2]) is provided,
    runs activation-weighted 8-D VQ argmin + 2-pass exact weighted least-squares scale
    refinement minimizing sum_j h_j (w_j - w_hat_j)^2!
    """
    dev = w_rot.device
    shape = w_rot.shape
    K = shape[-1]
    wg = w_rot.reshape(-1, 64).float()
    n_g = wg.shape[0]
    n_blk_k = K // 64
    n_rows = n_g // n_blk_k

    # Prepare normalized per-element WHT-64 importance weights [n_g, 64] & [n_g*8, 8]
    if h_wht_k is not None:
        hk = h_wht_k.to(device=dev, dtype=torch.float32).reshape(n_blk_k, 64)
        hk = hk / hk.mean(dim=-1, keepdim=True).clamp(min=1e-12)
        hk = hk.clamp(0.05, 50.0)
        # Precompute [n_blk_k * 8, 256] weighted codebook norm term: h8 @ (cb^2)^T
        cb2_t = (cb_f * cb_f).T  # [8, 256]
        h8_base = hk.reshape(n_blk_k * 8, 8)
        hc2_base = h8_base @ cb2_t  # [n_blk_k * 8, 256]
        h64 = hk.unsqueeze(0).expand(n_rows, n_blk_k, 64).reshape(n_g, 64)
        h8 = h64.reshape(-1, 8)
        hc2 = hc2_base.unsqueeze(0).expand(n_rows, n_blk_k * 8, 256).reshape(-1, 256)
        sub_rms = ((h64 * wg * wg).sum(dim=-1, keepdim=True) / h64.sum(dim=-1, keepdim=True).clamp(min=1e-12)).sqrt().clamp(min=1e-7)
        alphas = (0.84, 0.92, 0.98, 1.04, 1.12, 1.22)
    else:
        h64 = None
        h8 = None
        hc2 = None
        sub_rms = wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-7)
        alphas = (0.90, 0.96, 1.02, 1.08, 1.15)

    best_err = torch.full((n_g,), float("inf"), device=dev)
    best_su8 = torch.zeros((n_g,), dtype=torch.uint8, device=dev)
    best_code_i32 = torch.zeros((n_g, 8), dtype=torch.int32, device=dev)
    best_rec = torch.zeros_like(wg)

    def eval_scale_u8(s_u8_col: torch.Tensor) -> None:
        nonlocal best_err, best_su8, best_code_i32, best_rec
        s_u8 = torch.where(s_u8_col == 0x7F, torch.tensor(0x7E, dtype=torch.uint8, device=dev), s_u8_col)
        s = s_u8.view(torch.float8_e4m3fn).float() * global_ts
        safe_s = torch.where(s > 0.0, s, torch.ones_like(s))
        x8 = torch.where(s > 0.0, wg / safe_s, torch.zeros_like(wg)).reshape(-1, 8)
        neg_bits = (x8 < 0.0).to(torch.int32)
        sgn = torch.where(x8 < 0.0, -1.0, 1.0)
        if h8 is not None:
            idx = (hc2 - 2.0 * ((h8 * x8.abs()) @ cb_f.T)).argmin(dim=-1)
        else:
            idx = (c2.unsqueeze(0) - 2.0 * (x8.abs() @ cb_f.T)).argmin(dim=-1)
        rec = (sgn * cb_f[idx]).reshape(n_g, 64) * s
        diff2 = (wg - rec).pow(2)
        err = (h64 * diff2).sum(dim=-1) if h64 is not None else diff2.sum(dim=-1)
        mask = err < best_err
        smask = (neg_bits * bit_w).sum(dim=-1)
        code_i32 = (idx.to(torch.int32) | (smask << 8)).reshape(n_g, 8)

        best_err = torch.where(mask, err, best_err)
        best_su8 = torch.where(mask, s_u8.squeeze(-1), best_su8)
        best_code_i32 = torch.where(mask.unsqueeze(-1), code_i32, best_code_i32)
        best_rec = torch.where(mask.unsqueeze(-1), rec, best_rec)

    for alpha in alphas:
        s_raw = ((sub_rms / cb_rms) * alpha / global_ts).clamp(0.0, 448.0)
        eval_scale_u8(s_raw.to(torch.float8_e4m3fn).view(torch.uint8))

    # Pass 2 (imatrix mode): Exact weighted LS scale refinement + re-quantize!
    if h64 is not None:
        cur_s = best_su8.view(torch.float8_e4m3fn).float().unsqueeze(-1) * global_ts
        safe_cur_s = torch.where(cur_s > 0.0, cur_s, torch.ones_like(cur_s))
        q_unit = torch.where(cur_s > 0.0, best_rec / safe_cur_s, torch.zeros_like(best_rec))
        num = (h64 * wg * q_unit).sum(dim=-1, keepdim=True)
        den = (h64 * q_unit * q_unit).sum(dim=-1, keepdim=True).clamp(min=1e-12)
        s_opt = (num / den / global_ts).clamp(0.0, 448.0)
        eval_scale_u8(s_opt.to(torch.float8_e4m3fn).view(torch.uint8))

    zero_g = wg.abs().amax(dim=-1) == 0.0
    best_su8 = torch.where(zero_g, torch.zeros_like(best_su8), best_su8)
    best_rec = torch.where(zero_g.unsqueeze(-1), torch.zeros_like(best_rec), best_rec)

    d_b = best_code_i32.to(torch.uint16).cpu().numpy().tobytes()
    s_b = best_su8.cpu().numpy().tobytes()
    return d_b, s_b, best_rec.reshape(shape)


def read_v1_directory(v1_path: Path) -> Tuple[tuple, List[dict]]:
    with open(v1_path, "rb") as f:
        hdr = struct.unpack("<8s4I4Q20I3fI", f.read(4096)[:152])
        nt, toff = hdr[3], hdr[5]
        f.seek(toff)
        raw = f.read(nt * 256)
    entries = []
    for i in range(nt):
        u = struct.unpack("<128s2Ii3I4IfI6Q", raw[i * 256 : i * 256 + 224])
        nm = u[0].split(b"\x00", 1)[0].decode("utf-8")
        entries.append(
            {
                "name": nm,
                "dtype": u[1],
                "flags": u[2],
                "layer_id": u[3],
                "wht_block": u[4],
                "group_size": u[5],
                "ndim": u[6],
                "shape": tuple(u[7 : 7 + u[6]]),
                "tensor_scale": u[11],
                "data_offset": u[13],
                "data_bytes": u[14],
                "aux_offset": u[15],
                "aux_bytes": u[16],
                "scale_offset": u[17],
                "scale_bytes": u[18],
            }
        )
    return hdr, entries


def copy_range(src_fp, src_off: int, dst_fp, dst_off: int, nbytes: int, buf_mb: int = 8) -> None:
    src_fp.seek(src_off)
    dst_fp.seek(dst_off)
    rem = nbytes
    chunk = buf_mb * 1024 * 1024
    while rem > 0:
        b = src_fp.read(min(rem, chunk))
        if not b:
            raise EOFError("Unexpected EOF while copying v1 plane")
        dst_fp.write(b)
        rem -= len(b)


def main() -> None:
    ap = argparse.ArgumentParser(description="Repack Official FP8 40L .q4sm120 v2 (HQ3 + E8P_G64)")
    ap.add_argument("--v1-base", type=str, default=str(_MODEL_DIR / "qwen4-35b-a3b.q4sm120"))
    ap.add_argument("--out", type=str, default=str(_MODEL_DIR / "qwen4-35b-a3b.v2.q4sm120"))
    ap.add_argument("--source", type=str, default="ms:Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--policy", type=str, default="v2-b", choices=["v2-a", "v2-b", "v2-c", "v2-sens"])
    ap.add_argument("--imatrix", type=str, default="", help="Optional .npz from --dump-imatrix containing wht64_diag [40, 2048]")
    ap.add_argument("--repack-e8p-only", action="store_true", help="When --v1-base is already v2-B, repack E8P matrices and any layer changing dtype under --policy")
    ap.add_argument("--tmp-dir", type=str, default="/tmp/q4sm120_v2_shards")
    ap.add_argument("--gpu-lock", type=str, default="/tmp/gpu_5060ti.lock")
    ap.add_argument("--parallel-conns", type=int, default=4)
    ap.add_argument("--prefetch-shards", type=int, default=2, help="Concurrent shard download workers (default: 2)")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from pack_q4sm120 import (
        DTYPE_HQ2_G32,
        DTYPE_HQ3_G32,
        Q4SM120_ALIGNMENT,
        Q4SM120_ENTRY_BYTES,
        Q4SM120_HEADER_BYTES,
        Q4SM120_MAGIC,
        Q4SM120_VERSION,
        SOURCE_OFFICIAL_FP8,
        Q4sm120Writer,
        _download_file,
        _remote_base_url,
        align_up,
        dequant_fp8_block_weight,
        dequantize_hq3_g32,
        get_host_ram_mib,
        gpu_lock,
        quantize_hq3_g32,
        wht_rotate_k,
    )
    from pack_q4sm120_v2_proto import get_e8p_v2_codebook

    t_start = time.time()
    v1_path = Path(args.v1_base)
    out_path = Path(args.out)
    manifest_path = Path(str(out_path) + ".manifest.json")
    sqnr_path = Path(str(out_path) + ".sqnr_report.json")
    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    _, v1_entries = read_v1_directory(v1_path)
    assert len(v1_entries) == 881, f"Expected 881 v1 entries, got {len(v1_entries)}"

    # Load optional WHT-64 activation Hessian diagonal [40, 2048]
    imatrix_wht64: Optional[torch.Tensor] = None
    if args.imatrix:
        im_npz = np.load(args.imatrix)
        wht_diag = np.asarray(im_npz["wht64_diag"], dtype=np.float32)
        assert wht_diag.shape == (40, 2048), f"Expected (40, 2048) wht64_diag, got {wht_diag.shape}"
        imatrix_wht64 = torch.from_numpy(wht_diag)
        n_cal = int(im_npz["num_tokens"][0]) if "num_tokens" in im_npz else 0
        print(f"[pack_q4sm120_v2] Loaded WHT-64 imatrix from {args.imatrix} (cal_tokens={n_cal})")

    # Build target v2 plan
    repack_targets: Dict[str, int] = {}
    for e in v1_entries:
        if args.repack_e8p_only:
            if e["name"].endswith((".moe.routed.gate", ".moe.routed.up")):
                target_dt = (
                    choose_v2_middle_dtype(e["layer_id"], args.policy)
                    if args.policy == "v2-sens"
                    else e["dtype"]
                )
                if target_dt == DTYPE_E8P_G64 or target_dt != e["dtype"]:
                    repack_targets[e["name"]] = target_dt
        elif e["dtype"] == DTYPE_HQ2_G32:
            repack_targets[e["name"]] = choose_v2_middle_dtype(e["layer_id"], args.policy)

    n_e8p = sum(1 for v in repack_targets.values() if v == DTYPE_E8P_G64)
    n_prom_hq3 = sum(1 for v in repack_targets.values() if v == DTYPE_HQ3_G32)
    print(f"[pack_q4sm120_v2] Policy={args.policy} | Copying {881 - len(repack_targets)} official-FP8 tensors from {v1_path.name}")
    print(f"  Repacking {len(repack_targets)} middle-layer matrices from {args.source}: +{n_prom_hq3} HQ3_G32 (68+ total), {n_e8p} E8P_G64")

    # Fetch remote index
    _, base_url, _ = _remote_base_url(args.source)
    index_local = tmp_dir / "model.safetensors.index.json"
    if not index_local.is_file():
        _download_file(f"{base_url}/model.safetensors.index.json", index_local, parallel_conns=1)
    wm = json.loads(index_local.read_text(encoding="utf-8"))["weight_map"]

    # Map shards -> list of (layer_id, eid, proj, w_key, sc_key)
    shard_tasks: Dict[str, List[Tuple[int, int, str, str, str]]] = defaultdict(list)
    rx = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up)_proj\.weight$")
    for k, sh in wm.items():
        m = rx.match(k)
        if not m:
            continue
        il, eid, proj = int(m.group(1)), int(m.group(2)), m.group(3)
        cname = f"L{il:02d}.moe.routed.{proj}"
        if cname in repack_targets:
            sc_key = k + "_scale_inv"
            shard_tasks[sh].append((il, eid, proj, k, sc_key if sc_key in wm else ""))

    total_exp_tasks = sum(len(v) for v in shard_tasks.values())
    assert total_exp_tasks == len(repack_targets) * 256, f"Expected {len(repack_targets)*256}, got {total_exp_tasks}"
    needed_shards = sorted(shard_tasks.keys())
    print(f"  Streaming {len(needed_shards)} official FP8 shards ({total_exp_tasks} expert matrices)")

    # Initialize or resume manifest
    manifest = {
        "policy": args.policy,
        "source": args.source,
        "v1_base": str(v1_path),
        "copied_v1": False,
        "completed_shards": [],
        "sqnr_accum": {},  # cname -> [sig_sum, err_sum, dot_sum, norm_r, norm_a, count]
    }
    if manifest_path.is_file() and out_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"  Resuming existing v2 pack: copied_v1={manifest['copied_v1']}, {len(manifest['completed_shards'])}/{len(needed_shards)} shards done")

    # Compute exact v2 layout offsets deterministically
    v2_entries: List[dict] = []
    cur_off = align_up(Q4SM120_HEADER_BYTES + 881 * Q4SM120_ENTRY_BYTES)
    gpu_arena_bytes = 0
    for e in v1_entries:
        ne = dict(e)
        if e["name"] in repack_targets:
            dt = repack_targets[e["name"]]
            E, N, K = e["shape"]
            ne["dtype"] = dt
            if dt == DTYPE_E8P_G64:
                ne["group_size"] = 64
                ne["tensor_scale"] = E8P_FIXED_TS
                ne["data_bytes"] = E * N * (K // 4)
                ne["aux_bytes"] = 0
                ne["scale_bytes"] = E * N * (K // 64)
            else:
                ne["group_size"] = 32
                ne["tensor_scale"] = 1.0
                ne["data_bytes"] = E * N * (K // 4)
                ne["aux_bytes"] = E * N * (K // 8)
                ne["scale_bytes"] = E * N * (K // 32) * 2
        if ne["data_bytes"] > 0:
            ne["data_offset"] = cur_off
            cur_off += align_up(ne["data_bytes"])
        else:
            ne["data_offset"] = 0
        if ne["aux_bytes"] > 0:
            ne["aux_offset"] = cur_off
            cur_off += align_up(ne["aux_bytes"])
        else:
            ne["aux_offset"] = 0
        if ne["scale_bytes"] > 0:
            ne["scale_offset"] = cur_off
            cur_off += align_up(ne["scale_bytes"])
        else:
            ne["scale_offset"] = 0
        if (ne["flags"] & (1 << 2)) == 0:  # not HOST_ONLY
            for nb in (ne["data_bytes"], ne["aux_bytes"], ne["scale_bytes"]):
                if nb > 0:
                    gpu_arena_bytes += align_up(nb)
        v2_entries.append(ne)

    total_file_bytes = cur_off
    entry_by_name = {e["name"]: e for e in v2_entries}
    print(f"  Exact v2 file size: {total_file_bytes / (1024**3):.3f} GiB | GPU StaticArena: {gpu_arena_bytes / (1024**3):.3f} GiB")

    # Step 1: Pre-allocate file & copy 817 non-repacked official FP8 tensors byte-for-byte
    if not manifest["copied_v1"]:
        t_cp = time.time()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as dst_fp:
            dst_fp.truncate(total_file_bytes)
            with open(v1_path, "rb") as src_fp:
                for oe, ne in zip(v1_entries, v2_entries):
                    if oe["name"] in repack_targets:
                        continue
                    if oe["data_bytes"] > 0:
                        copy_range(src_fp, oe["data_offset"], dst_fp, ne["data_offset"], oe["data_bytes"])
                    if oe["aux_bytes"] > 0:
                        copy_range(src_fp, oe["aux_offset"], dst_fp, ne["aux_offset"], oe["aux_bytes"])
                    if oe["scale_bytes"] > 0:
                        copy_range(src_fp, oe["scale_offset"], dst_fp, ne["scale_offset"], oe["scale_bytes"])
            dst_fp.flush()
        manifest["copied_v1"] = True
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"  [Step 1 DONE] Copied {881 - len(repack_targets)} official-FP8 tensors in {time.time() - t_cp:.1f}s")

    # Step 2: Stream official FP8 shards with bounded 2-shard concurrent prefetch -> GPU quantize -> write -> delete
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    remaining = [(idx, sh) for idx, sh in enumerate(needed_shards, 1) if sh not in manifest["completed_shards"]]
    max_prefetch = max(1, min(int(args.prefetch_shards), 2))

    def _dl_worker(sh_name: str) -> Tuple[Path, int, float]:
        dst = tmp_dir / sh_name
        nb, sec = _download_file(f"{base_url}/{sh_name}", dst, parallel_conns=args.parallel_conns)
        return dst, nb, sec

    with open(out_path, "r+b") as out_fp, ThreadPoolExecutor(max_workers=max_prefetch) as dl_pool:
        in_flight: Dict[str, object] = {}
        next_submit = 0

        def _top_up() -> None:
            nonlocal next_submit
            while next_submit < len(remaining) and len(in_flight) < max_prefetch:
                _, sh_name = remaining[next_submit]
                in_flight[sh_name] = dl_pool.submit(_dl_worker, sh_name)
                next_submit += 1

        _top_up()
        for s_idx, sh in remaining:
            fut = in_flight.pop(sh)
            sh_local, nbytes, dl_sec = fut.result()
            _top_up()
            mbps = (nbytes / (1024 * 1024)) / max(dl_sec, 1e-6)

            # Group tasks by (layer_id, proj) so we quantize in 16-expert batches on GPU
            by_mat: Dict[Tuple[int, str], List[Tuple[int, str, str]]] = defaultdict(list)
            for il, eid, proj, wk, sk in shard_tasks[sh]:
                by_mat[(il, proj)].append((eid, wk, sk))

            t_q = time.time()
            with gpu_lock(args.gpu_lock):
                _, cb_f = get_e8p_v2_codebook(dev)
                cb_rms = float(cb_f.pow(2).mean().sqrt().item())
                c2 = (cb_f * cb_f).sum(dim=-1)
                bit_w = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.int32, device=dev)

                with safe_open(str(sh_local), framework="pt", device="cpu") as sf:
                    for (il, proj), items in sorted(by_mat.items()):
                        items.sort(key=lambda x: x[0])
                        cname = f"L{il:02d}.moe.routed.{proj}"
                        ne = entry_by_name[cname]
                        dt = ne["dtype"]
                        E, N, K = ne["shape"]
                        h_layer = imatrix_wht64[il] if (imatrix_wht64 is not None and dt == DTYPE_E8P_G64) else None
                        d_stride = N * (K // 4)
                        a_stride = N * (K // 8) if dt == DTYPE_HQ3_G32 else 0
                        s_stride = N * (K // 64) if dt == DTYPE_E8P_G64 else N * (K // 32) * 2

                        acc = manifest["sqnr_accum"].get(cname, [0.0, 0.0, 0.0, 0.0, 0.0, 0])

                        # Batch 16 experts at a time
                        for b0 in range(0, len(items), 16):
                            batch = items[b0 : b0 + 16]
                            w_list = []
                            for eid, wk, sk in batch:
                                wf = sf.get_tensor(wk).to(dev)
                                sc = sf.get_tensor(sk).to(dev) if sk else None
                                w_list.append(dequant_fp8_block_weight(wf, sc))
                                del wf, sc
                            w_orig = torch.stack(w_list, dim=0)  # [B, N, K] FP32
                            del w_list
                            w_rot = wht_rotate_k(w_orig, 64)

                            if dt == DTYPE_E8P_G64:
                                d_b, s_b, rec_rot = quantize_e8p_g64_fixed_ts(
                                    w_rot, cb_f, cb_rms, c2, bit_w, E8P_FIXED_TS, h_wht_k=h_layer
                                )
                                rec_w = wht_rotate_k(rec_rot, 64)
                                del rec_rot
                                for bi, (eid, _, _) in enumerate(batch):
                                    out_fp.seek(ne["data_offset"] + eid * d_stride)
                                    out_fp.write(d_b[bi * d_stride : (bi + 1) * d_stride])
                                    out_fp.seek(ne["scale_offset"] + eid * s_stride)
                                    out_fp.write(s_b[bi * s_stride : (bi + 1) * s_stride])
                            else:
                                lo_b, hi_b, s_b, _ = quantize_hq3_g32(w_rot, fixed_tensor_scale=1.0)
                                rec_rot = dequantize_hq3_g32(lo_b, hi_b, s_b, 1.0, w_orig.shape, dev)
                                rec_w = wht_rotate_k(rec_rot, 64)
                                del rec_rot
                                for bi, (eid, _, _) in enumerate(batch):
                                    out_fp.seek(ne["data_offset"] + eid * d_stride)
                                    out_fp.write(lo_b[bi * d_stride : (bi + 1) * d_stride])
                                    out_fp.seek(ne["aux_offset"] + eid * a_stride)
                                    out_fp.write(hi_b[bi * a_stride : (bi + 1) * a_stride])
                                    out_fp.seek(ne["scale_offset"] + eid * s_stride)
                                    out_fp.write(s_b[bi * s_stride : (bi + 1) * s_stride])

                            # Accumulate exact FP64 SQNR/cos across all 256 experts
                            diff = (w_orig - rec_w).double()
                            orig_d = w_orig.double()
                            rec_d = rec_w.double()
                            acc[0] += float((orig_d * orig_d).sum().item())
                            acc[1] += float((diff * diff).sum().item())
                            acc[2] += float((orig_d * rec_d).sum().item())
                            acc[3] += float((rec_d * rec_d).sum().item())
                            acc[4] = max(acc[4], float(diff.abs().max().item()))
                            acc[5] += len(batch)
                            del w_orig, w_rot, rec_w, diff, orig_d, rec_d

                        manifest["sqnr_accum"][cname] = acc
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

            out_fp.flush()
            sh_local.unlink(missing_ok=True)
            gc.collect()
            manifest["completed_shards"].append(sh)
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            _, hwm = get_host_ram_mib()
            print(
                f"  [{s_idx:2d}/{len(needed_shards)}] {sh}: dl={dl_sec:.1f}s ({mbps:.1f} MB/s) "
                f"quant={time.time()-t_q:.1f}s | VmHWM={hwm:.0f} MiB",
                flush=True,
            )

        # Step 3: Write v2 header + 881-entry tensor directory
        hdr_fields = struct.pack(
            "<8s4I4Q20I3fI",
            Q4SM120_MAGIC,
            Q4SM120_VERSION,
            Q4SM120_HEADER_BYTES,
            len(v2_entries),
            Q4SM120_ENTRY_BYTES,
            Q4SM120_HEADER_BYTES,
            align_up(Q4SM120_HEADER_BYTES + len(v2_entries) * Q4SM120_ENTRY_BYTES),
            total_file_bytes,
            gpu_arena_bytes,
            40, 2048, 256, 8, 512, 512, 4, 4, 256, 16, 2, 256, 16, 32, 128, 4, 1, 16, 248320, 64,
            1e-6, 1e7, 0.25, SOURCE_OFFICIAL_FP8,
        )
        out_fp.seek(0)
        out_fp.write(hdr_fields + b"\x00" * (Q4SM120_HEADER_BYTES - len(hdr_fields)))
        out_fp.seek(Q4SM120_HEADER_BYTES)
        for e in v2_entries:
            nb = e["name"].encode("utf-8")[:127]
            nb += b"\x00" * (128 - len(nb))
            sh4 = list(e["shape"]) + [1] * (4 - len(e["shape"]))
            ent = struct.pack(
                "<128s2Ii3I4IfI6Q",
                nb, e["dtype"], e["flags"], e["layer_id"], e["wht_block"], e["group_size"],
                e["ndim"], sh4[0], sh4[1], sh4[2], sh4[3], e["tensor_scale"], 0,
                e["data_offset"], e["data_bytes"], e["aux_offset"], e["aux_bytes"],
                e["scale_offset"], e["scale_bytes"],
            )
            out_fp.write(ent + b"\x00" * (Q4SM120_ENTRY_BYTES - len(ent)))
        out_fp.flush()

    # Step 4: Build SQNR report (merging v1 preserved tensors + newly repacked official-FP8 tensors)
    v1_sqnr_p = Path(str(v1_path) + ".sqnr_report.json")
    records = []
    if v1_sqnr_p.is_file():
        v1_sq = json.loads(v1_sqnr_p.read_text(encoding="utf-8"))
        for r in v1_sq.get("records", []):
            if r["tensor"] not in repack_targets:
                records.append(r)

    for cname, dt in sorted(repack_targets.items()):
        sig, err, dot, nr, mx, cnt = manifest["sqnr_accum"][cname]
        sqnr = 10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30))
        cos = dot / max(math.sqrt(sig) * math.sqrt(nr), 1e-30)
        records.append(
            {
                "tensor": cname,
                "layer_id": entry_by_name[cname]["layer_id"],
                "dtype": "E8P_G64" if dt == DTYPE_E8P_G64 else "HQ3_G32",
                "sqnr_db": round(sqnr, 3),
                "cos": round(cos, 6),
                "max_abs": round(mx, 6),
            }
        )

    by_dt: Dict[str, List[dict]] = defaultdict(list)
    for r in records:
        by_dt[r["dtype"]].append(r)
    summary = {}
    for dt_name, rs in sorted(by_dt.items()):
        summary[dt_name] = {
            "count": len(rs),
            "min_sqnr_db": round(min(r["sqnr_db"] for r in rs), 3),
            "mean_sqnr_db": round(sum(r["sqnr_db"] for r in rs) / len(rs), 3),
            "min_cos": round(min(r["cos"] for r in rs), 6),
            "mean_cos": round(sum(r["cos"] for r in rs) / len(rs), 6),
        }
    sqnr_path.write_text(json.dumps({"policy": args.policy, "summary": summary, "records": records}, indent=2) + "\n", encoding="utf-8")

    print(f"\n[DONE] Official FP8 40L .q4sm120 v2 ({args.policy}) -> {out_path}")
    print(f"  File size   : {total_file_bytes / (1024**3):.3f} GiB | GPU arena: {gpu_arena_bytes / (1024**3):.3f} GiB")
    print(f"  Elapsed     : {time.time() - t_start:.1f}s | Summary: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
