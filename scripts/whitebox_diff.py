#!/usr/bin/env python3
"""
whitebox_diff.py — Universal Hardware-Agnostic White-Box SASS + NCU + Roofline Floor Harness

Zero-extra-dependency Python 3.12 CLI that extracts exact microarchitectural coordinates from:
  1. Physical Speed-of-Light Roofline Floor (`floor` — hardware presets, JSON profile, or `--auto-gpu`)
  2. `cuobjdump -sass` / `nvdisasm` / `ncu --page source` instruction mix, ratios & `sass_fingerprint`
  3. `ncu --csv` hardware performance counters (safely serialized under optional `flock`
     or parsed from saved CSV files)

Then diffs an "ours/target" kernel against a "champion/reference" kernel (and optional physical floor)
to produce:
  - Machine-readable JSON coordinate-gap summary
  - Crisp Markdown diff table + ranked actionable architectural root causes

Subcommands:
  floor          Compute hardware-agnostic physical speed-of-light roofline floor & headroom
  list-symbols   List CUDA kernel symbols (and resource usage) in an ELF/cubin/obj/archive/so
  sass           Extract and summarize SASS instruction mix, ratios & structural `sass_fingerprint`
  ncu            Run `ncu --csv` under flock (or parse existing CSV) and summarize hardware metrics
  diff           Side-by-side SASS + NCU (+ optional physical floor) white-box coordinate diff
"""

from __future__ import annotations

import argparse
import collections
import csv
import ctypes
import datetime as _dt
import io
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Hardware-Agnostic Presets & Live GPU Auto-Probing
# ---------------------------------------------------------------------------
HARDWARE_PRESETS: Dict[str, Dict[str, Any]] = {
    "rtx5060ti_sm120": {
        "preset": "rtx5060ti_sm120",
        "device": "NVIDIA GeForce RTX 5060 Ti",
        "arch": "sm_120",
        "sm_count": 36,
        "l2_mib": 32.0,
        "dram_bw_gbs": 448.0,
        "dram_bw_eff_gbs": 382.94,
        "peak_fp32_tf": 23.7,
        "peak_bf16_tf": 48.97,
        "peak_fp16_tf": 48.97,
        "peak_fp8_tf": 168.84,
        "peak_fp8_legacy_tf": 101.67,
        "peak_fp4_tf": 352.75,
    },
    "rtx4090_sm89": {
        "preset": "rtx4090_sm89",
        "device": "NVIDIA GeForce RTX 4090",
        "arch": "sm_89",
        "sm_count": 128,
        "l2_mib": 72.0,
        "dram_bw_gbs": 1008.0,
        "dram_bw_eff_gbs": 900.0,
        "peak_fp32_tf": 82.6,
        "peak_bf16_tf": 165.2,
        "peak_fp16_tf": 165.2,
        "peak_fp8_tf": 330.3,
        "peak_fp4_tf": None,
    },
    "h100_sm90": {
        "preset": "h100_sm90",
        "device": "NVIDIA H100 SXM5 80GB",
        "arch": "sm_90",
        "sm_count": 132,
        "l2_mib": 50.0,
        "dram_bw_gbs": 3350.0,
        "dram_bw_eff_gbs": 3000.0,
        "peak_fp32_tf": 66.9,
        "peak_bf16_tf": 989.4,
        "peak_fp16_tf": 989.4,
        "peak_fp8_tf": 1978.9,
        "peak_fp4_tf": None,
    },
    "b200_sm100": {
        "preset": "b200_sm100",
        "device": "NVIDIA B200 SXM",
        "arch": "sm_100",
        "sm_count": 148,
        "l2_mib": 126.0,
        "dram_bw_gbs": 8000.0,
        "dram_bw_eff_gbs": 7200.0,
        "peak_fp32_tf": 80.0,
        "peak_bf16_tf": 2250.0,
        "peak_fp16_tf": 2250.0,
        "peak_fp8_tf": 4500.0,
        "peak_fp4_tf": 9000.0,
    },
    "custom": {
        "preset": "custom",
        "device": "Custom GPU",
        "arch": "sm_unknown",
        "sm_count": 0,
        "l2_mib": 0.0,
        "dram_bw_gbs": 0.0,
        "dram_bw_eff_gbs": 0.0,
        "peak_fp32_tf": None,
        "peak_bf16_tf": None,
        "peak_fp16_tf": None,
        "peak_fp8_tf": None,
        "peak_fp4_tf": None,
    },
}

# Backward-compatible aliases (defaulting to rtx5060ti_sm120 preset values)
HW_SM_COUNT = HARDWARE_PRESETS["rtx5060ti_sm120"]["sm_count"]
HW_L2_MIB = HARDWARE_PRESETS["rtx5060ti_sm120"]["l2_mib"]
HW_DRAM_THEO_GBS = HARDWARE_PRESETS["rtx5060ti_sm120"]["dram_bw_gbs"]
HW_DRAM_D2D_GBS = HARDWARE_PRESETS["rtx5060ti_sm120"]["dram_bw_eff_gbs"]
HW_BF16_TF = HARDWARE_PRESETS["rtx5060ti_sm120"]["peak_bf16_tf"]
HW_FP8_CUBLAS_TF = HARDWARE_PRESETS["rtx5060ti_sm120"]["peak_fp8_legacy_tf"]
HW_FP8_2X_TF = HARDWARE_PRESETS["rtx5060ti_sm120"]["peak_fp8_tf"]
HW_NVFP4_TF = HARDWARE_PRESETS["rtx5060ti_sm120"]["peak_fp4_tf"]

DEFAULT_LOCK_FILE = os.environ.get("WHITEBOX_GPU_LOCK", "/tmp/gpu_5060ti.lock")


def _probe_cudart_attributes() -> Dict[str, Any]:
    """Lightweight ctypes query via libcudart (no PyTorch/external deps)."""
    info: Dict[str, Any] = {}
    lib_candidates = [
        "libcudart.so",
        "/usr/local/cuda-12.8/lib64/libcudart.so",
        "/usr/local/cuda/lib64/libcudart.so",
    ]
    lib = None
    for path in lib_candidates:
        try:
            lib = ctypes.CDLL(path)
            break
        except OSError:
            continue
    if lib is None:
        return info

    # cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device)
    # Standard stable enum IDs across CUDA 11/12/13:
    # 16=multiProcessorCount, 38=l2CacheSize, 36=memoryClockRate(kHz),
    # 37=globalMemoryBusWidth(bits), 75=computeCapabilityMajor, 76=computeCapabilityMinor
    try:
        fn = lib.cudaDeviceGetAttribute
        fn.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        fn.restype = ctypes.c_int

        def _attr(attr_id: int) -> Optional[int]:
            val = ctypes.c_int(0)
            if fn(ctypes.byref(val), attr_id, 0) == 0:
                return int(val.value)
            return None

        sms = _attr(16)
        l2 = _attr(38)
        mclk = _attr(36)
        mbus = _attr(37)
        maj = _attr(75)
        min_cc = _attr(76)
        if sms and sms > 0:
            info["sm_count"] = sms
        if l2 and l2 > 0:
            info["l2_mib"] = round(l2 / (1024.0 * 1024.0), 2)
        if maj is not None and min_cc is not None and maj > 0:
            info["arch"] = f"sm_{maj}{min_cc}"
        if mclk and mbus and mclk > 0 and mbus > 0:
            # DDR/GDDR/HBM effective theoretical BW = 2 * memClock(Hz) * busWidth(bytes)
            bw = 2.0 * (mclk * 1e3) * (mbus / 8.0) / 1e9
            info["dram_bw_gbs"] = round(bw, 2)
    except Exception:
        pass
    return info


def probe_live_gpu(lock_file: Optional[str] = None) -> Dict[str, Any]:
    """Probe the live GPU via nvidia-smi + libcudart and match preset ceilings when recognized."""
    probed: Dict[str, Any] = dict(HARDWARE_PRESETS["custom"])
    probed["preset"] = "auto_gpu"

    smi = shutil.which("nvidia-smi")
    if smi:
        cmd = [
            smi,
            "--query-gpu=name,memory.total,clocks.max.sm,clocks.max.memory",
            "--format=csv,noheader,nounits",
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=5)
            if res.returncode == 0 and res.stdout.strip():
                parts = [x.strip() for x in res.stdout.strip().splitlines()[0].split(",")]
                if parts and parts[0]:
                    probed["device"] = parts[0]
                if len(parts) > 1 and _safe_float(parts[1]):
                    probed["vram_mib"] = _safe_float(parts[1])
        except Exception:
            pass

    cuda_info = _probe_cudart_attributes()

    # Match well-known GPU presets for measured peak compute ceilings
    dev_l = str(probed.get("device", "")).lower()
    matched_preset: Optional[str] = None
    if "5060 ti" in dev_l or (cuda_info.get("arch") == "sm_120" and cuda_info.get("sm_count") == 36):
        matched_preset = "rtx5060ti_sm120"
    elif "4090" in dev_l or (cuda_info.get("arch") == "sm_89" and cuda_info.get("sm_count") == 128):
        matched_preset = "rtx4090_sm89"
    elif "h100" in dev_l or (cuda_info.get("arch") == "sm_90" and cuda_info.get("sm_count") == 132):
        matched_preset = "h100_sm90"
    elif "b200" in dev_l or (cuda_info.get("arch") == "sm_100" and cuda_info.get("sm_count") == 148):
        matched_preset = "b200_sm100"

    if matched_preset:
        base = dict(HARDWARE_PRESETS[matched_preset])
        if probed.get("device") and probed["device"] != "Custom GPU":
            base["device"] = probed["device"]
        if "vram_mib" in probed:
            base["vram_mib"] = probed["vram_mib"]
        probed = base

    # Enrich/override exact live SM count, L2, arch, and memory BW from libcudart if accessible
    for k in ("sm_count", "l2_mib", "arch"):
        if k in cuda_info:
            probed[k] = cuda_info[k]
    if "dram_bw_gbs" in cuda_info and not matched_preset:
        probed["dram_bw_gbs"] = cuda_info["dram_bw_gbs"]
        probed["dram_bw_eff_gbs"] = round(cuda_info["dram_bw_gbs"] * 0.85, 2)

    return probed


def resolve_hw_profile(
    preset: Optional[str] = None,
    profile_path: Optional[str] = None,
    auto_gpu: bool = False,
    lock_file: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve active GPU hardware profile from preset / JSON profile / live probe / CLI overrides."""
    if auto_gpu:
        hw = probe_live_gpu(lock_file=lock_file)
    elif preset and preset in HARDWARE_PRESETS:
        hw = dict(HARDWARE_PRESETS[preset])
    else:
        hw = dict(HARDWARE_PRESETS["rtx5060ti_sm120"])

    if profile_path:
        raw = json.loads(Path(profile_path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"--hw-profile JSON must be an object: {profile_path}")
        # Support both `name` and `device` keys seamlessly
        if "name" in raw and "device" not in raw:
            raw["device"] = raw["name"]
        for k, v in raw.items():
            if v is not None:
                hw[k] = v
        hw["preset"] = raw.get("preset", Path(profile_path).stem)

    if overrides:
        for k, v in overrides.items():
            if v is not None:
                hw[k] = v

    # Ensure dram_bw_eff_gbs falls back cleanly to dram_bw_gbs if only dram_bw_gbs was overridden
    if not hw.get("dram_bw_eff_gbs") and hw.get("dram_bw_gbs"):
        hw["dram_bw_eff_gbs"] = hw["dram_bw_gbs"]
    if overrides and overrides.get("dram_bw_gbs") is not None and overrides.get("dram_bw_eff_gbs") is None:
        hw["dram_bw_eff_gbs"] = overrides["dram_bw_gbs"]
    if profile_path:
        raw_p = json.loads(Path(profile_path).read_text(encoding="utf-8"))
        if "dram_bw_gbs" in raw_p and "dram_bw_eff_gbs" not in raw_p:
            hw["dram_bw_eff_gbs"] = raw_p["dram_bw_gbs"]

    return hw

# Curated, sm_120 (RTX 5060 Ti) verified NCU 2025.4.1 metric set (zero n/a)
DEFAULT_NCU_METRICS: List[str] = [
    "gpu__time_duration.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__inst_executed.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes.sum",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct",
    "l1tex__t_sector_hit_rate.pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__grid_size",
    "launch__block_size",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_static",
    "launch__shared_mem_per_block_dynamic",
    "launch__waves_per_multiprocessor",
    "launch__occupancy_limit_registers",
    "launch__occupancy_limit_shared_mem",
    "launch__occupancy_limit_blocks",
    "launch__occupancy_limit_warps",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_not_selected_per_warp_active.pct",
    "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_drain_per_warp_active.pct",
    "smsp__warp_issue_stalled_selected_per_warp_active.pct",
    "smsp__warp_issue_stalled_membar_per_warp_active.pct",
    "smsp__warp_issue_stalled_tex_throttle_per_warp_active.pct",
]

STALL_METRIC_MAP: Dict[str, str] = {
    "long_scoreboard": "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "short_scoreboard": "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "mio_throttle": "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
    "math_pipe_throttle": "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    "wait": "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "barrier": "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "not_selected": "smsp__warp_issue_stalled_not_selected_per_warp_active.pct",
    "lg_throttle": "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct",
    "drain": "smsp__warp_issue_stalled_drain_per_warp_active.pct",
    "selected": "smsp__warp_issue_stalled_selected_per_warp_active.pct",
    "membar": "smsp__warp_issue_stalled_membar_per_warp_active.pct",
    "tex_throttle": "smsp__warp_issue_stalled_tex_throttle_per_warp_active.pct",
}


# ---------------------------------------------------------------------------
# Tool Discovery & Subprocess Helpers
# ---------------------------------------------------------------------------
def _find_cuda_tool(name: str) -> str:
    candidates = [
        shutil.which(name),
        f"/usr/local/cuda-12.8/bin/{name}",
        f"/usr/local/cuda/bin/{name}",
    ]
    if name == "ncu":
        candidates.insert(1, "/opt/nvidia/nsight-compute/2025.4.1/ncu")
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(f"Could not locate required CUDA tool '{name}' in PATH or /usr/local/cuda-12.8/bin")


def _demangle(symbol: str) -> str:
    cppfilt = shutil.which("c++filt")
    if not cppfilt or not symbol.startswith("_Z"):
        return symbol
    try:
        res = subprocess.run([cppfilt, symbol], capture_output=True, text=True, check=False)
        out = res.stdout.strip()
        return out if out else symbol
    except OSError:
        return symbol


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip().replace(",", "")
    if not s or s.lower() in {"n/a", "nan", "inf", "-inf", "none", ""}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _fmt_num(val: Optional[float], decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    if decimals == 0:
        return f"{val:,.0f}{suffix}"
    return f"{val:,.{decimals}f}{suffix}"


def _fmt_delta(ours: Optional[float], champ: Optional[float], decimals: int = 2, suffix: str = "") -> str:
    if ours is None or champ is None:
        return "n/a"
    diff = ours - champ
    sign = "+" if diff >= 0 else ""
    if decimals == 0:
        return f"{sign}{diff:,.0f}{suffix}"
    return f"{sign}{diff:,.{decimals}f}{suffix}"


def _fmt_ratio(ours: Optional[float], champ: Optional[float]) -> str:
    if ours is None or champ is None or champ == 0:
        return "n/a"
    return f"{ours / champ:.2f}x"


# ---------------------------------------------------------------------------
# SASS Extraction & Parsing (sm_120a / Blackwell)
# ---------------------------------------------------------------------------
_RE_FUNC_HEADER = re.compile(r"^\s*Function\s*:\s*(\S+)")
_RE_NVDISASM_FUNC = re.compile(r"^\s*\.global\s+(\S+)")
_RE_NVDISASM_TEXT = re.compile(r"^\s*\.section\s+\.text\.(\S+)")
_RE_INST_LINE = re.compile(
    r"^\s*(?:/\*[0-9a-fA-F]+\*/|0x[0-9a-fA-F]+)\s+(?:(@!?U?P[T0-9]+)\s+)?([A-Z][A-Z0-9_.]*)\b(.*)"
)
_RE_NCU_SASS_KERNEL = re.compile(r"^\s*Kernel Name\s+(.+?)\s*$")
_RE_RES_FUNC = re.compile(r"^\s*Function\s+(\S+):\s*$")
_RE_RES_PAIR = re.compile(r"([A-Z0-9_\[\]]+):(\d+)")
_RE_ARCH = re.compile(r"^\s*arch\s*=\s*(\S+)")
_RE_BARRIERS = re.compile(r"barriers\s*[:=]\s*(\d+)", re.IGNORECASE)


def parse_res_usage(text: str) -> Dict[str, Dict[str, int]]:
    """Parse `cuobjdump -res-usage` output into {symbol: {REG, STACK, SHARED, LOCAL, ...}}."""
    res: Dict[str, Dict[str, int]] = {}
    cur_fn: Optional[str] = None
    for line in text.splitlines():
        m_fn = _RE_RES_FUNC.match(line)
        if m_fn:
            cur_fn = m_fn.group(1)
            res.setdefault(cur_fn, {})
            continue
        if cur_fn is not None:
            pairs = _RE_RES_PAIR.findall(line)
            if pairs:
                for k, v in pairs:
                    res[cur_fn][k] = int(v)
            elif line.strip() == "" or line.startswith("Fatbin"):
                cur_fn = None
    return res


def list_binary_symbols(binary_path: str, pattern: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return list of kernel symbols + resource usage from an ELF/cubin/o/a/so."""
    cuobjdump = _find_cuda_tool("cuobjdump")
    res_map: Dict[str, Dict[str, int]] = {}
    try:
        r_out = subprocess.run(
            [cuobjdump, "-res-usage", binary_path],
            capture_output=True,
            text=True,
            check=False,
        )
        res_map = parse_res_usage(r_out.stdout)
    except OSError:
        pass

    s_out = subprocess.run(
        [cuobjdump, "-symbols", binary_path],
        capture_output=True,
        text=True,
        check=False,
    )
    symbols: List[str] = []
    seen = set()
    for line in s_out.stdout.splitlines():
        if "STT_FUNC" in line and "STO_ENTRY" in line:
            toks = line.split()
            if toks:
                sym = toks[-1]
                if sym not in seen:
                    seen.add(sym)
                    symbols.append(sym)
    for sym in res_map.keys():
        if sym not in seen:
            seen.add(sym)
            symbols.append(sym)

    rx = re.compile(pattern, re.IGNORECASE) if pattern else None
    results: List[Dict[str, Any]] = []
    for sym in symbols:
        dem = _demangle(sym)
        if rx and not (rx.search(sym) or rx.search(dem)):
            continue
        results.append(
            {
                "symbol": sym,
                "demangled": dem,
                "resources": res_map.get(sym, {}),
            }
        )
    return results


def _resolve_symbol_in_binary(binary_path: str, symbol_query: Optional[str]) -> Tuple[Optional[str], Dict[str, int]]:
    syms = list_binary_symbols(binary_path)
    if not syms:
        return symbol_query, {}
    if not symbol_query:
        return syms[0]["symbol"], syms[0]["resources"]

    # 1. Exact match on mangled or demangled
    for s in syms:
        if s["symbol"] == symbol_query or s["demangled"] == symbol_query:
            return s["symbol"], s["resources"]
    # 2. Substring match
    sub = [s for s in syms if symbol_query in s["symbol"] or symbol_query in s["demangled"]]
    if len(sub) == 1:
        return sub[0]["symbol"], sub[0]["resources"]
    if len(sub) > 1:
        # Prefer shortest exact-ish match
        sub.sort(key=lambda x: len(x["symbol"]))
        return sub[0]["symbol"], sub[0]["resources"]
    # 3. Regex match
    try:
        rx = re.compile(symbol_query, re.IGNORECASE)
    except re.error:
        return symbol_query, {}
    matched = [s for s in syms if rx.search(s["symbol"]) or rx.search(s["demangled"])]
    if matched:
        matched.sort(key=lambda x: len(x["symbol"]))
        return matched[0]["symbol"], matched[0]["resources"]
    return symbol_query, {}


def dump_sass_text(
    binary_path: Optional[str] = None,
    sass_file: Optional[str] = None,
    symbol: Optional[str] = None,
    use_nvdisasm: bool = False,
) -> Tuple[str, Optional[str], Dict[str, int]]:
    """Obtain SASS text, resolved symbol name, and cuobjdump resource usage."""
    if sass_file:
        text = Path(sass_file).read_text(encoding="utf-8", errors="replace")
        return text, symbol, {}

    if not binary_path:
        raise ValueError("Either binary_path or sass_file must be provided")
    if not os.path.exists(binary_path):
        raise FileNotFoundError(f"Binary not found: {binary_path}")

    resolved_sym, res_usage = _resolve_symbol_in_binary(binary_path, symbol)

    if use_nvdisasm or binary_path.endswith(".cubin"):
        # Try cuobjdump first unless nvdisasm requested; cuobjdump handles fatbins & cubins
        if use_nvdisasm:
            nvdisasm = _find_cuda_tool("nvdisasm")
            cmd = [nvdisasm, "-c", binary_path]
            out = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout, resolved_sym, res_usage

    cuobjdump = _find_cuda_tool("cuobjdump")
    cmd = [cuobjdump, "-sass"]
    if resolved_sym:
        cmd.extend(["-fun", resolved_sym])
    cmd.append(binary_path)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    text = proc.stdout
    # Fallback: if -fun didn't match (e.g. cubin/raw archive naming quirk), dump all and slice
    if "Function :" not in text and resolved_sym:
        proc2 = subprocess.run([cuobjdump, "-sass", binary_path], capture_output=True, text=True, check=False)
        text = proc2.stdout
    return text, resolved_sym, res_usage


def _extract_function_blocks(sass_text: str) -> Dict[str, Tuple[str, List[str]]]:
    """Split SASS dump into {func_name: (arch, [lines...])}."""
    blocks: Dict[str, Tuple[str, List[str]]] = {}
    cur_arch = "unknown"
    cur_fn: Optional[str] = None
    cur_lines: List[str] = []

    def _flush() -> None:
        nonlocal cur_fn, cur_lines
        if cur_fn is not None and cur_lines:
            if cur_fn in blocks:
                # Prefer sm_120a / sm_120 block if multiple arches exist
                prev_arch, prev_lines = blocks[cur_fn]
                if "120" in cur_arch and "120" not in prev_arch:
                    blocks[cur_fn] = (cur_arch, cur_lines)
                elif len(cur_lines) > len(prev_lines) and "120" not in prev_arch:
                    blocks[cur_fn] = (cur_arch, cur_lines)
            else:
                blocks[cur_fn] = (cur_arch, cur_lines)
        cur_fn = None
        cur_lines = []

    for line in sass_text.splitlines():
        m_arch = _RE_ARCH.match(line)
        if m_arch:
            cur_arch = m_arch.group(1)
            continue
        if line.strip().startswith("code for "):
            cur_arch = line.strip().split()[-1]
            continue
        m_fn = _RE_FUNC_HEADER.match(line)
        if m_fn:
            _flush()
            cur_fn = m_fn.group(1)
            continue
        m_nv = _RE_NVDISASM_TEXT.match(line)
        if m_nv:
            _flush()
            cur_fn = m_nv.group(1).strip('"')
            continue
        m_ncu = _RE_NCU_SASS_KERNEL.match(line)
        if m_ncu:
            _flush()
            cur_fn = m_ncu.group(1)
            continue
        if line.startswith("Fatbin ") or line.startswith("member "):
            _flush()
            continue
        if cur_fn is not None:
            cur_lines.append(line)
    _flush()

    # If raw SASS snippet with no Function header, treat entire dump as one unnamed kernel
    if not blocks:
        raw_lines = sass_text.splitlines()
        if any(_RE_INST_LINE.match(ln) for ln in raw_lines):
            blocks["<unnamed_sass>"] = (cur_arch, raw_lines)
    return blocks


def classify_sass_opcode(op: str) -> List[str]:
    """Classify a single sm_120a SASS opcode into exact architectural categories."""
    base = op.split(".")[0]
    tags: List[str] = []

    # 1. Tensor Core MMA (Blackwell sm_120a/sm_100 + Hopper sm_90 + Ada/Ampere)
    if base in {"HMMA", "QMMA", "OMMA", "QGMMA", "GMMA", "WGMMA", "IMMA", "BMMA", "DMMA", "FMMA", "MMA", "UTCMMA"}:
        tags.append("mma")
        tags.append(f"mma_{base.lower()}")

    # 2. Scalar / Vector FMA & FP Math
    if base in {"FFMA", "HFMA2", "DFMA", "FMUL", "FADD", "HMUL2", "HADD2", "DMUL", "DADD", "MUFU"}:
        tags.append("fp_math")
        if base in {"FFMA", "HFMA2", "DFMA"}:
            tags.append("fma")
        if base == "MUFU":
            tags.append("mufu")

    # 3. TMA (Blackwell/Hopper Tensor Memory Accelerator)
    if base.startswith("UTMA"):
        tags.append("tma")
        if base == "UTMALDG":
            tags.append("utmaldg")
        elif base == "UTMASTG":
            tags.append("utmastg")
        elif base in {"UTMACCTL", "UTMACMDFLUSH", "UTMAPF"}:
            tags.append("utmacctl")

    # 4. Global / Async / Shared / Local Memory
    if base == "LDG":
        tags.append("ldg")
        if ".128" in op:
            tags.append("ldg_128")
        elif ".64" in op:
            tags.append("ldg_64")
        else:
            tags.append("ldg_narrow")
    elif base == "STG":
        tags.append("stg")
        if ".128" in op:
            tags.append("stg_128")
    elif base == "LDGSTS":
        tags.append("ldgsts")
    elif base == "LDSM":
        tags.append("ldsm")
    elif base == "STSM":
        tags.append("stsm")
    elif base == "LDS":
        tags.append("lds")
        if ".128" in op:
            tags.append("lds_128")
    elif base == "STS":
        tags.append("sts")
        if ".128" in op:
            tags.append("sts_128")
    elif base == "LDL":
        tags.append("ldl")
        tags.append("spill")
    elif base == "STL":
        tags.append("stl")
        tags.append("spill")
    elif base in {"ATOMG", "REDG", "ATOMS", "REDS"}:
        tags.append("atomic")

    # 5. Shuffle / Sync / Barriers / Warp Specialization
    if base == "SHFL":
        tags.append("shfl")
    elif base in {"SETMAXREG", "USETMAXREG"}:
        tags.append("setmaxreg")
    elif base in {"BAR", "WARPSYNC", "SYNCS", "MEMBAR", "FENCE", "ELECT", "ARRIVES", "WARPGROUP"}:
        tags.append("bar_sync")
        if base == "BAR":
            tags.append("bar")
        elif base == "SYNCS":
            tags.append("syncs")
    elif base == "DEPBAR":
        tags.append("depbar")

    # 6. Type Conversions & Bit Packing
    if base in {"F2FP", "I2F", "F2I", "F2F", "I2I", "I2IP", "F2IP", "PRMT"}:
        tags.append("conv_pack")
        if base == "F2FP":
            tags.append("f2fp")
        elif base == "I2F":
            tags.append("i2f")
        elif base == "F2I":
            tags.append("f2i")
        elif base == "PRMT":
            tags.append("prmt")

    # 7. Integer ALU / Address / Control (BSSY/BSYNC are compiler branch-reconvergence ops)
    if base in {"IADD3", "IADD", "IMAD", "LEA", "ULEA", "SHF", "LOP3", "UIADD3", "UIMAD", "USHF", "ULOP3"}:
        tags.append("int_addr")
    if base in {"BRA", "EXIT", "CALL", "RET", "JMP", "BRX", "BSSY", "BSYNC"}:
        tags.append("ctrl")
    if base in {"LDC", "LDCU", "MOV", "UMOV", "SEL", "USEL", "S2R", "CS2R", "R2UR", "S2UR"}:
        tags.append("misc_move")

    return tags


def analyze_sass(
    sass_text: str,
    symbol_query: Optional[str] = None,
    res_usage: Optional[Dict[str, int]] = None,
    source_label: str = "",
) -> Dict[str, Any]:
    """Parse SASS text for a single selected kernel and compute exact instruction mix & ratios."""
    blocks = _extract_function_blocks(sass_text)
    if not blocks:
        raise ValueError(f"No SASS function blocks found in {source_label or 'input'}")

    chosen_fn: Optional[str] = None
    if symbol_query:
        if symbol_query in blocks:
            chosen_fn = symbol_query
        else:
            for fn in blocks:
                if symbol_query in fn or symbol_query in _demangle(fn):
                    chosen_fn = fn
                    break
            if chosen_fn is None:
                rx = re.compile(symbol_query, re.IGNORECASE)
                for fn in blocks:
                    if rx.search(fn) or rx.search(_demangle(fn)):
                        chosen_fn = fn
                        break
    if chosen_fn is None:
        # Pick the largest function block if no symbol filter matched
        chosen_fn = max(blocks.keys(), key=lambda k: len(blocks[k][1]))

    arch, lines = blocks[chosen_fn]
    total_insts = 0
    predicated_insts = 0
    op_counter: collections.Counter[str] = collections.Counter()
    cat_counter: collections.Counter[str] = collections.Counter()
    mma_variants: collections.Counter[str] = collections.Counter()
    tma_variants: collections.Counter[str] = collections.Counter()

    # Estimate max register index touched in SASS if res_usage unavailable
    max_reg_seen = -1
    max_ureg_seen = -1
    re_r = re.compile(r"\bR(\d+)\b")
    re_ur = re.compile(r"\bUR(\d+)\b")

    for ln in lines:
        m = _RE_INST_LINE.match(ln)
        if not m:
            continue
        pred, op, rest = m.group(1), m.group(2), m.group(3)
        total_insts += 1
        if pred:
            predicated_insts += 1
        op_counter[op] += 1
        tags = classify_sass_opcode(op)
        for t in tags:
            cat_counter[t] += 1
        if "mma" in tags:
            mma_variants[op] += 1
        if "tma" in tags:
            tma_variants[op] += 1

        for rm in re_r.findall(rest):
            idx = int(rm)
            if idx < 255 and idx > max_reg_seen:
                max_reg_seen = idx
        for urm in re_ur.findall(rest):
            idx = int(urm)
            if idx < 63 and idx > max_ureg_seen:
                max_ureg_seen = idx

    def pct(n: int) -> float:
        return (100.0 * n / total_insts) if total_insts > 0 else 0.0

    mma_cnt = cat_counter["mma"]
    fma_cnt = cat_counter["fma"]
    fp_cnt = cat_counter["fp_math"]
    tma_cnt = cat_counter["tma"]
    ldg_cnt = cat_counter["ldg"]
    ldg128_cnt = cat_counter["ldg_128"]
    stg_cnt = cat_counter["stg"]
    ldgsts_cnt = cat_counter["ldgsts"]
    ldsm_cnt = cat_counter["ldsm"]
    lds_cnt = cat_counter["lds"]
    sts_cnt = cat_counter["sts"]
    shfl_cnt = cat_counter["shfl"]
    bar_cnt = cat_counter["bar"]
    bar_sync_cnt = cat_counter["bar_sync"]
    depbar_cnt = cat_counter["depbar"]
    conv_cnt = cat_counter["conv_pack"]
    ldl_cnt = cat_counter["ldl"]
    stl_cnt = cat_counter["stl"]
    spill_cnt = ldl_cnt + stl_cnt
    mem_total = tma_cnt + ldg_cnt + stg_cnt + ldgsts_cnt + ldsm_cnt + lds_cnt + sts_cnt

    # Async copy paradigm classification
    if tma_cnt > 0:
        copy_mode = "TMA (UTMALDG)"
    elif ldgsts_cnt > 0:
        copy_mode = "cp.async (LDGSTS)"
    elif ldg_cnt > 0:
        copy_mode = "Direct Global (LDG)"
    else:
        copy_mode = "None"

    # Compute paradigm classification & structural fingerprint
    if mma_cnt > 0:
        top_mma = mma_variants.most_common(1)[0][0]
        if top_mma.startswith("OMMA"):
            compute_mode = f"Tensor Core NVFP4 ({top_mma})"
            compute_class = "OMMA.SF" if ".SF" in top_mma else "OMMA"
        elif top_mma.startswith("QMMA.SF"):
            compute_mode = f"Tensor Core 2x FP8 MXF8 ({top_mma})"
            compute_class = "QMMA.SF"
        elif top_mma.startswith("UTCMMA"):
            compute_mode = f"Tensor Core tcgen05 ({top_mma})"
            compute_class = "UTCMMA"
        elif top_mma.startswith("QGMMA") or top_mma.startswith("GMMA") or top_mma.startswith("WGMMA"):
            compute_mode = f"Tensor Core WGMMA ({top_mma})"
            compute_class = top_mma.split(".")[0]
        elif top_mma.startswith("QMMA"):
            compute_mode = f"Tensor Core FP8 ({top_mma})"
            compute_class = "QMMA"
        elif top_mma.startswith("HMMA"):
            compute_mode = f"Tensor Core BF16/FP16 ({top_mma})"
            compute_class = "HMMA"
        else:
            compute_mode = f"Tensor Core ({top_mma})"
            compute_class = top_mma.split(".")[0]
    elif fma_cnt > 0:
        compute_mode = "SIMT FMA (FFMA/HFMA2)"
        compute_class = "FMA"
    else:
        compute_mode = "Scalar/Memory"
        compute_class = "SCALAR"

    # Copy class for structural fingerprint
    if tma_cnt > 0:
        copy_class = "TMA"
    elif ldgsts_cnt > 0:
        copy_class = "LDGSTS"
    elif ldg128_cnt > 0 and ldg128_cnt >= ldg_cnt * 0.5:
        copy_class = "LDG128"
    elif ldg_cnt > 0:
        copy_class = "LDG"
    else:
        copy_class = "NONE"

    stsm_cnt = cat_counter["stsm"]
    syncs_cnt = cat_counter["syncs"]
    setmaxreg_cnt = cat_counter["setmaxreg"]

    if ldsm_cnt > 0 and stsm_cnt > 0:
        smem_class = "LDSM+STSM"
    elif ldsm_cnt > 0:
        smem_class = "LDSM"
    elif lds_cnt > 0 or sts_cnt > 0:
        smem_class = "LDS"
    else:
        smem_class = "NONE"

    sched_parts: List[str] = []
    if setmaxreg_cnt > 0:
        sched_parts.append("SETMAXREG")
    if syncs_cnt > 0:
        sched_parts.append("SYNCS")
    if bar_cnt > 0:
        sched_parts.append("BAR")
    if shfl_cnt > 0:
        sched_parts.append("SHFL")
    sync_schedule_class = "+".join(sched_parts) if sched_parts else "NONE"
    has_warp_spec = bool(setmaxreg_cnt > 0 or (tma_cnt > 0 and syncs_cnt > 0))
    spill_tag = "SPILL" if spill_cnt > 0 else "0SPILL"
    signature = f"{compute_class}|{copy_class}|{sync_schedule_class}|{smem_class}|{spill_tag}"

    denom = max(total_insts, 1)
    bucket_vector = {
        "mma": round(mma_cnt / denom, 4),
        "fma": round(fma_cnt / denom, 4),
        "tma": round(tma_cnt / denom, 4),
        "ldgsts": round(ldgsts_cnt / denom, 4),
        "ldg128": round(ldg128_cnt / denom, 4),
        "ldg_other": round(max(0, ldg_cnt - ldg128_cnt) / denom, 4),
        "ldsm": round(ldsm_cnt / denom, 4),
        "lds_sts": round((lds_cnt + sts_cnt + stsm_cnt) / denom, 4),
        "stg": round(stg_cnt / denom, 4),
        "shfl": round(shfl_cnt / denom, 4),
        "sync_bar": round((bar_sync_cnt + depbar_cnt) / denom, 4),
        "conv_pack": round(conv_cnt / denom, 4),
        "int_addr": round(cat_counter["int_addr"] / denom, 4),
        "ctrl": round(cat_counter["ctrl"] / denom, 4),
        "spill": round(spill_cnt / denom, 4),
    }

    sass_fingerprint: Dict[str, Any] = {
        "signature": signature,
        "compute_class": compute_class,
        "copy_class": copy_class,
        "smem_class": smem_class,
        "sync_schedule_class": sync_schedule_class,
        "has_warp_spec": has_warp_spec,
        "has_spills": bool(spill_cnt > 0),
        "bucket_vector": bucket_vector,
    }

    res = dict(res_usage or {})
    regs_reported = res.get("REG", max_reg_seen + 1 if max_reg_seen >= 0 else None)

    return {
        "symbol": chosen_fn,
        "demangled": _demangle(chosen_fn),
        "arch": arch,
        "source": source_label,
        "total_insts": total_insts,
        "predicated_insts": predicated_insts,
        "compute_mode": compute_mode,
        "copy_mode": copy_mode,
        "sass_fingerprint": sass_fingerprint,
        "resources": {
            "registers": regs_reported,
            "registers_from_elf": res.get("REG"),
            "max_reg_index_sass": max_reg_seen if max_reg_seen >= 0 else None,
            "max_ureg_index_sass": max_ureg_seen if max_ureg_seen >= 0 else None,
            "stack_bytes": res.get("STACK"),
            "static_smem_bytes": res.get("SHARED"),
            "local_bytes": res.get("LOCAL"),
        },
        "counts": {
            "mma": mma_cnt,
            "mma_hmma": cat_counter["mma_hmma"],
            "mma_qmma": cat_counter["mma_qmma"],
            "mma_omma": cat_counter["mma_omma"],
            "mma_qgmma": cat_counter["mma_qgmma"],
            "fma": fma_cnt,
            "fp_math": fp_cnt,
            "mufu": cat_counter["mufu"],
            "tma": tma_cnt,
            "utmaldg": cat_counter["utmaldg"],
            "utmastg": cat_counter["utmastg"],
            "utmacctl": cat_counter["utmacctl"],
            "ldg": ldg_cnt,
            "ldg_128": ldg128_cnt,
            "ldg_64": cat_counter["ldg_64"],
            "ldg_narrow": cat_counter["ldg_narrow"],
            "stg": stg_cnt,
            "stg_128": cat_counter["stg_128"],
            "ldgsts": ldgsts_cnt,
            "ldsm": ldsm_cnt,
            "stsm": stsm_cnt,
            "lds": lds_cnt,
            "lds_128": cat_counter["lds_128"],
            "sts": sts_cnt,
            "sts_128": cat_counter["sts_128"],
            "shfl": shfl_cnt,
            "bar": bar_cnt,
            "syncs": syncs_cnt,
            "setmaxreg": setmaxreg_cnt,
            "bar_sync": bar_sync_cnt,
            "depbar": depbar_cnt,
            "conv_pack": conv_cnt,
            "f2fp": cat_counter["f2fp"],
            "i2f": cat_counter["i2f"],
            "f2i": cat_counter["f2i"],
            "prmt": cat_counter["prmt"],
            "ldl": ldl_cnt,
            "stl": stl_cnt,
            "spill": spill_cnt,
            "int_addr": cat_counter["int_addr"],
            "ctrl": cat_counter["ctrl"],
            "mem_total": mem_total,
        },
        "ratios": {
            "mma_pct": round(pct(mma_cnt), 3),
            "fma_pct": round(pct(fma_cnt), 3),
            "fp_math_pct": round(pct(fp_cnt), 3),
            "tma_pct": round(pct(tma_cnt), 3),
            "mem_pct": round(pct(mem_total), 3),
            "ldg128_of_ldg_pct": round((100.0 * ldg128_cnt / ldg_cnt), 2) if ldg_cnt > 0 else None,
            "ldsm_to_lds_ratio": round(ldsm_cnt / lds_cnt, 3) if lds_cnt > 0 else (float(ldsm_cnt) if ldsm_cnt else 0.0),
            "mma_to_mem_ratio": round(mma_cnt / mem_total, 3) if mem_total > 0 else 0.0,
            "sync_pct": round(pct(shfl_cnt + bar_sync_cnt + depbar_cnt), 3),
            "conv_pct": round(pct(conv_cnt), 3),
            "int_addr_pct": round(pct(cat_counter["int_addr"]), 3),
            "spill_pct": round(pct(spill_cnt), 3),
        },
        "mma_variants": dict(mma_variants.most_common(10)),
        "tma_variants": dict(tma_variants.most_common(10)),
        "top_opcodes": [
            {"opcode": op, "count": cnt, "pct": round(pct(cnt), 2)}
            for op, cnt in op_counter.most_common(15)
        ],
    }


# ---------------------------------------------------------------------------
# NCU Execution & CSV Parsing (Long-Format + Raw Wide Format)
# ---------------------------------------------------------------------------
def run_ncu_capture(
    cmd_str: str,
    kernel_regex: Optional[str] = None,
    launch_skip: int = 0,
    launch_count: int = 1,
    metrics: Optional[Sequence[str]] = None,
    lock_file: Optional[str] = DEFAULT_LOCK_FILE,
    cache_control: str = "all",
    csv_out: Optional[str] = None,
) -> str:
    """Execute `ncu --csv` safely serialized under flock and return raw stdout."""
    ncu = _find_cuda_tool("ncu")
    metric_list = list(metrics) if metrics else list(DEFAULT_NCU_METRICS)

    ncu_args: List[str] = [
        ncu,
        "--csv",
        "--cache-control",
        cache_control,
        "--metrics",
        ",".join(metric_list),
    ]
    if kernel_regex:
        karg = kernel_regex if kernel_regex.startswith("regex:") else f"regex:{kernel_regex}"
        ncu_args.extend(["--kernel-name", karg])
    if launch_skip > 0:
        ncu_args.extend(["--launch-skip", str(launch_skip)])
    if launch_count > 0:
        ncu_args.extend(["--launch-count", str(launch_count)])

    target_argv = shlex.split(cmd_str)
    full_cmd = ncu_args + target_argv

    if lock_file:
        flock = shutil.which("flock")
        if flock:
            full_cmd = [flock, lock_file] + full_cmd

    proc = subprocess.run(full_cmd, capture_output=True, text=True, check=False)
    combined = proc.stdout
    if proc.returncode != 0 and '"ID","Process ID"' not in combined:
        raise RuntimeError(
            f"ncu failed (rc={proc.returncode}):\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{combined[:2000]}"
        )
    if csv_out:
        Path(csv_out).parent.mkdir(parents=True, exist_ok=True)
        Path(csv_out).write_text(combined, encoding="utf-8")
    return combined


def _convert_duration_us(val: Optional[float], unit: str) -> Optional[float]:
    if val is None:
        return None
    u = unit.strip().lower()
    if u in {"ns", "nanosecond", "nanoseconds"}:
        return val / 1000.0
    if u in {"us", "usecond", "µs", "microsecond", "microseconds"}:
        return val
    if u in {"ms", "msecond", "millisecond", "milliseconds"}:
        return val * 1000.0
    if u in {"s", "second", "seconds"}:
        return val * 1e6
    # Default heuristic: NCU raw duration is usually ns if > 1000 else us
    return val / 1000.0


def _convert_bytes(val: Optional[float], unit: str) -> Optional[float]:
    if val is None:
        return None
    u = unit.strip().lower().split("/")[0].strip()
    if u in {"b", "byte", "bytes", ""}:
        return val
    if u in {"kb", "kbyte", "kbytes"}:
        return val * 1e3
    if u in {"kib"}:
        return val * 1024.0
    if u in {"mb", "mbyte", "mbytes"}:
        return val * 1e6
    if u in {"mib"}:
        return val * 1024.0 * 1024.0
    if u in {"gb", "gbyte", "gbytes"}:
        return val * 1e9
    if u in {"gib"}:
        return val * (1024.0**3)
    return val


def parse_ncu_csv(csv_text: str) -> List[Dict[str, Any]]:
    """Parse both NCU default long-format CSV and `--page raw` wide-format CSV."""
    lines = csv_text.splitlines()
    header_idx = None
    for idx, ln in enumerate(lines):
        if ln.startswith('"ID","Process ID"') or ln.startswith("ID,Process ID"):
            header_idx = idx
            break
    if header_idx is None:
        raise ValueError("Could not find NCU CSV header row ('ID','Process ID',...) in input")

    csv_body = "\n".join(lines[header_idx:])
    reader = csv.reader(io.StringIO(csv_body))
    header = next(reader)
    col_idx = {h.strip(): i for i, h in enumerate(header)}

    is_long = "Metric Name" in col_idx and "Metric Value" in col_idx

    kernels_by_id: Dict[str, Dict[str, Any]] = {}
    kernel_order: List[str] = []

    if is_long:
        for row in reader:
            if not row or len(row) < len(header):
                continue
            kid = row[col_idx["ID"]].strip()
            if not kid.isdigit():
                continue
            if kid not in kernels_by_id:
                kernel_order.append(kid)
                kernels_by_id[kid] = {
                    "id": int(kid),
                    "kernel_name": row[col_idx["Kernel Name"]].strip(),
                    "block_size_str": row[col_idx["Block Size"]].strip() if "Block Size" in col_idx else "",
                    "grid_size_str": row[col_idx["Grid Size"]].strip() if "Grid Size" in col_idx else "",
                    "device": row[col_idx["Device"]].strip() if "Device" in col_idx else "",
                    "cc": row[col_idx["CC"]].strip() if "CC" in col_idx else "",
                    "raw_metrics": {},
                    "units": {},
                }
            mname = row[col_idx["Metric Name"]].strip()
            munit = row[col_idx["Metric Unit"]].strip() if "Metric Unit" in col_idx else ""
            mval = _safe_float(row[col_idx["Metric Value"]])
            kernels_by_id[kid]["raw_metrics"][mname] = mval
            kernels_by_id[kid]["units"][mname] = munit
    else:
        # Wide format (`--page raw`): second row is units row (ID == "")
        units_row: List[str] = []
        for row in reader:
            if not row:
                continue
            if row[0].strip() == "":
                units_row = row
                continue
            kid = row[0].strip()
            if not kid.isdigit():
                continue
            raw_metrics: Dict[str, Optional[float]] = {}
            units: Dict[str, str] = {}
            for i, col_name in enumerate(header):
                if i < 11:
                    continue
                if i < len(row):
                    raw_metrics[col_name] = _safe_float(row[i])
                    units[col_name] = units_row[i].strip() if i < len(units_row) else ""
            kernel_order.append(kid)
            kernels_by_id[kid] = {
                "id": int(kid),
                "kernel_name": row[col_idx["Kernel Name"]].strip(),
                "block_size_str": row[col_idx["Block Size"]].strip() if "Block Size" in col_idx else "",
                "grid_size_str": row[col_idx["Grid Size"]].strip() if "Grid Size" in col_idx else "",
                "device": row[col_idx["Device"]].strip() if "Device" in col_idx else "",
                "cc": row[col_idx["CC"]].strip() if "CC" in col_idx else "",
                "raw_metrics": raw_metrics,
                "units": units,
            }

    return [_normalize_ncu_record(kernels_by_id[k]) for k in kernel_order]


def _normalize_ncu_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    rm: Dict[str, Optional[float]] = rec["raw_metrics"]
    units: Dict[str, str] = rec["units"]

    def get(name: str, *alts: str) -> Tuple[Optional[float], str]:
        for k in (name, *alts):
            if k in rm and rm[k] is not None:
                return rm[k], units.get(k, "")
        return None, ""

    dur_raw, dur_unit = get("gpu__time_duration.sum", "gpu__time_duration.avg")
    duration_us = _convert_duration_us(dur_raw, dur_unit)

    dram_bytes_raw, dram_bytes_unit = get("dram__bytes.sum")
    dram_bytes = _convert_bytes(dram_bytes_raw, dram_bytes_unit)

    dram_bw_gbs: Optional[float] = None
    if dram_bytes is not None and duration_us is not None and duration_us > 0:
        dram_bw_gbs = (dram_bytes / 1e9) / (duration_us * 1e-6)

    static_smem_raw, static_smem_u = get("launch__shared_mem_per_block_static")
    dynamic_smem_raw, dynamic_smem_u = get("launch__shared_mem_per_block_dynamic")
    static_smem = _convert_bytes(static_smem_raw, static_smem_u)
    dynamic_smem = _convert_bytes(dynamic_smem_raw, dynamic_smem_u)
    total_smem: Optional[float] = None
    if static_smem is not None or dynamic_smem is not None:
        total_smem = (static_smem or 0.0) + (dynamic_smem or 0.0)

    stalls: Dict[str, float] = {}
    for short_name, metric_name in STALL_METRIC_MAP.items():
        v, _ = get(metric_name)
        if v is not None:
            stalls[short_name] = round(v, 2)

    # Sort non-selected warp stalls descending to highlight bottlenecks
    top_stalls = sorted(
        [(k, v) for k, v in stalls.items() if k != "selected"],
        key=lambda kv: kv[1],
        reverse=True,
    )

    grid_size, _ = get("launch__grid_size")
    block_size, _ = get("launch__block_size")
    regs, _ = get("launch__registers_per_thread")
    waves, _ = get("launch__waves_per_multiprocessor")
    lim_regs, _ = get("launch__occupancy_limit_registers")
    lim_smem, _ = get("launch__occupancy_limit_shared_mem")
    lim_blks, _ = get("launch__occupancy_limit_blocks")
    lim_warps, _ = get("launch__occupancy_limit_warps")

    occ_limiter = "unknown"
    lims = {
        "registers": lim_regs,
        "shared_mem": lim_smem,
        "blocks": lim_blks,
        "warps": lim_warps,
    }
    valid_lims = {k: v for k, v in lims.items() if v is not None and v > 0}
    if valid_lims:
        min_v = min(valid_lims.values())
        occ_limiter = "/".join(k for k, v in valid_lims.items() if v == min_v)

    return {
        "id": rec["id"],
        "kernel_name": rec["kernel_name"],
        "grid_size_str": rec["grid_size_str"],
        "block_size_str": rec["block_size_str"],
        "duration_us": round(duration_us, 3) if duration_us is not None else None,
        "sm_throughput_pct": get("sm__throughput.avg.pct_of_peak_sustained_elapsed")[0],
        "tensor_pipe_cycles_pct": get("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed")[0],
        "tensor_pipe_inst_pct": get("sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_elapsed")[0],
        "fma_pipe_cycles_pct": get("sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed")[0],
        "inst_executed": get("sm__inst_executed.sum")[0],
        "dram_throughput_pct": get("dram__throughput.avg.pct_of_peak_sustained_elapsed")[0],
        "dram_bytes": dram_bytes,
        "dram_bw_gbs": round(dram_bw_gbs, 2) if dram_bw_gbs is not None else None,
        "l2_throughput_pct": get("lts__throughput.avg.pct_of_peak_sustained_elapsed")[0],
        "l2_hit_rate_pct": get("lts__t_sector_hit_rate.pct")[0],
        "l1_hit_rate_pct": get("l1tex__t_sector_hit_rate.pct")[0],
        "achieved_occupancy_pct": get("sm__warps_active.avg.pct_of_peak_sustained_active")[0],
        "launch": {
            "grid_size": int(grid_size) if grid_size is not None else None,
            "block_size": int(block_size) if block_size is not None else None,
            "registers_per_thread": int(regs) if regs is not None else None,
            "static_smem_bytes": int(static_smem) if static_smem is not None else None,
            "dynamic_smem_bytes": int(dynamic_smem) if dynamic_smem is not None else None,
            "total_smem_bytes": int(total_smem) if total_smem is not None else None,
            "waves_per_sm": round(waves, 2) if waves is not None else None,
            "occupancy_limiter": occ_limiter,
            "occupancy_limits": {k: int(v) for k, v in valid_lims.items()},
        },
        "stalls_pct": stalls,
        "top_stalls": [{"reason": k, "pct": v} for k, v in top_stalls[:6]],
    }


def select_ncu_record(
    records: List[Dict[str, Any]],
    filter_regex: Optional[str] = None,
    index: int = -1,
) -> Dict[str, Any]:
    filtered = records
    if filter_regex:
        rx = re.compile(filter_regex, re.IGNORECASE)
        filtered = [r for r in records if rx.search(r["kernel_name"])]
    if not filtered:
        names = [r["kernel_name"] for r in records[:10]]
        raise ValueError(f"No NCU records matched filter '{filter_regex}'. Available: {names}")
    return filtered[index]


def compare_sass_fingerprints(
    fp_a: Dict[str, Any],
    fp_b: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare two `sass_fingerprint` dicts to distinguish paradigm jumps from cosmetic tweaks."""
    va = fp_a.get("bucket_vector") or {}
    vb = fp_b.get("bucket_vector") or {}
    keys = sorted(set(va.keys()) | set(vb.keys()))
    l1 = sum(abs(float(va.get(k, 0.0)) - float(vb.get(k, 0.0))) for k in keys)
    dot = sum(float(va.get(k, 0.0)) * float(vb.get(k, 0.0)) for k in keys)
    na = math.sqrt(sum(float(va.get(k, 0.0)) ** 2 for k in keys))
    nb = math.sqrt(sum(float(vb.get(k, 0.0)) ** 2 for k in keys))
    cos = (dot / (na * nb)) if (na > 0 and nb > 0) else 0.0

    sig_a = fp_a.get("signature", "")
    sig_b = fp_b.get("signature", "")
    same_paradigm = (
        fp_a.get("compute_class") == fp_b.get("compute_class")
        and fp_a.get("copy_class") == fp_b.get("copy_class")
        and fp_a.get("has_warp_spec") == fp_b.get("has_warp_spec")
    )
    return {
        "ours_signature": sig_a,
        "champ_signature": sig_b,
        "exact_signature_match": sig_a == sig_b,
        "same_paradigm": same_paradigm,
        "l1_bucket_distance": round(l1, 4),
        "cosine_similarity": round(cos, 4),
    }


# ---------------------------------------------------------------------------
# Physical Speed-of-Light Roofline Floor Calculator (Hardware-Agnostic)
# ---------------------------------------------------------------------------
def _derive_op_workload(
    op: Optional[str],
    dtype: str,
    bytes_val: Optional[float],
    flops_val: Optional[float],
    m: Optional[int] = None,
    n: Optional[int] = None,
    k: Optional[int] = None,
    out_dtype: str = "bf16",
    b: int = 1,
    hq: Optional[int] = None,
    hkv: Optional[int] = None,
    q_len: Optional[int] = None,
    kv_len: Optional[int] = None,
    d: Optional[int] = None,
    causal: bool = False,
) -> Tuple[float, float, Dict[str, Any]]:
    """Return (logical_bytes, flops, op_meta) from raw values or op shorthand."""
    dt = dtype.lower().strip()
    out_dt = out_dtype.lower().strip()
    elem_bytes_map = {
        "fp32": 4.0,
        "tf32": 4.0,
        "bf16": 2.0,
        "fp16": 2.0,
        "fp8": 1.0,
        "mxfp8": 1.0 + 1.0 / 32.0,
        "fp4": 0.5 + 1.0 / 16.0,
        "nvfp4": 0.5 + 1.0 / 16.0,
    }
    meta: Dict[str, Any] = {"op": op or "custom", "dtype": dt}

    calc_bytes = bytes_val
    calc_flops = flops_val

    if op:
        op_l = op.lower().strip()
        if op_l == "gemm":
            if not (m and n and k):
                raise ValueError("--op gemm requires --m, --n, and --k")
            in_b = elem_bytes_map.get(dt, 2.0)
            out_b = elem_bytes_map.get(out_dt, 2.0)
            if calc_flops is None:
                calc_flops = 2.0 * float(m) * float(n) * float(k)
            if calc_bytes is None:
                calc_bytes = (float(m) * float(k) + float(n) * float(k)) * in_b + float(m) * float(n) * out_b
            meta.update({"m": m, "n": n, "k": k, "out_dtype": out_dt})
        elif op_l == "attention":
            if not (hq and hkv and q_len and kv_len and d):
                raise ValueError("--op attention requires --hq, --hkv, --q-len, --kv-len, and --d")
            in_b = elem_bytes_map.get(dt, 2.0)
            if calc_flops is None:
                factor = 0.5 if causal else 1.0
                calc_flops = 4.0 * float(b) * float(hq) * float(q_len) * float(kv_len) * float(d) * factor
            if calc_bytes is None:
                kv_b = float(b) * 2.0 * float(hkv) * float(kv_len) * float(d) * in_b
                qo_b = float(b) * 2.0 * float(hq) * float(q_len) * float(d) * in_b
                calc_bytes = kv_b + qo_b
            meta.update({"b": b, "hq": hq, "hkv": hkv, "q_len": q_len, "kv_len": kv_len, "d": d, "causal": causal})
        else:
            raise ValueError(f"Unsupported --op '{op}'. Supported: gemm, attention")

    if calc_bytes is None and calc_flops is None:
        raise ValueError("Provide --bytes and/or --flops, or use --op gemm|attention with dimensions")

    return float(calc_bytes or 0.0), float(calc_flops or 0.0), meta


def _peak_tf_for_dtype(hw: Dict[str, Any], dtype: str) -> Optional[float]:
    dt = dtype.lower().strip()
    if dt in {"fp4", "nvfp4"}:
        return _safe_float(hw.get("peak_fp4_tf"))
    if dt in {"fp8", "mxfp8"}:
        return _safe_float(hw.get("peak_fp8_tf"))
    if dt == "fp16":
        return _safe_float(hw.get("peak_fp16_tf")) or _safe_float(hw.get("peak_bf16_tf"))
    if dt == "bf16":
        return _safe_float(hw.get("peak_bf16_tf")) or _safe_float(hw.get("peak_fp16_tf"))
    if dt in {"fp32", "tf32"}:
        return _safe_float(hw.get("peak_fp32_tf")) or _safe_float(hw.get("peak_bf16_tf"))
    return _safe_float(hw.get("peak_bf16_tf"))


def compute_physical_floor(
    hw: Dict[str, Any],
    logical_bytes: float,
    flops: float,
    dtype: str = "bf16",
    op_meta: Optional[Dict[str, Any]] = None,
    actual_us: Optional[float] = None,
    actual_dram_bytes: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute hardware-agnostic physical speed-of-light floor and optional headroom ratios."""
    theo_bw = _safe_float(hw.get("dram_bw_gbs")) or 0.0
    eff_bw = _safe_float(hw.get("dram_bw_eff_gbs")) or theo_bw
    peak_tf = _peak_tf_for_dtype(hw, dtype)

    t_mem_us = (logical_bytes / (eff_bw * 1e9)) * 1e6 if (logical_bytes > 0 and eff_bw > 0) else 0.0
    t_mem_theo_us = (logical_bytes / (theo_bw * 1e9)) * 1e6 if (logical_bytes > 0 and theo_bw > 0) else 0.0
    t_comp_us = (flops / (peak_tf * 1e12)) * 1e6 if (flops > 0 and peak_tf and peak_tf > 0) else 0.0
    t_floor_us = max(t_mem_us, t_comp_us)

    ai = (flops / logical_bytes) if (logical_bytes > 0 and flops > 0) else 0.0
    ridge = ((peak_tf * 1e12) / (eff_bw * 1e9)) if (peak_tf and eff_bw > 0) else None
    if t_comp_us > 0 and t_mem_us > 0:
        regime = "compute_bound" if t_comp_us >= t_mem_us else "memory_bound"
    elif t_comp_us > 0:
        regime = "compute_bound"
    else:
        regime = "memory_bound"

    headroom: Optional[Dict[str, Any]] = None
    if actual_us is not None or actual_dram_bytes is not None:
        headroom = {
            "actual_us": round(actual_us, 3) if actual_us is not None else None,
            "actual_dram_bytes": actual_dram_bytes,
            "time_vs_floor_ratio": round(actual_us / t_floor_us, 4) if (actual_us and t_floor_us > 0) else None,
            "sol_efficiency_pct": round((t_floor_us / actual_us) * 100.0, 2) if (actual_us and actual_us > 0 and t_floor_us > 0) else None,
            "bytes_amplification_ratio": round(actual_dram_bytes / logical_bytes, 4) if (actual_dram_bytes is not None and logical_bytes > 0) else None,
            "effective_tflops": round((flops * 1e-12) / (actual_us * 1e-6), 2) if (actual_us and actual_us > 0 and flops > 0) else None,
            "effective_algo_gbs": round((logical_bytes * 1e-9) / (actual_us * 1e-6), 2) if (actual_us and actual_us > 0 and logical_bytes > 0) else None,
        }

    return {
        "timestamp": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": hw,
        "workload": {
            **(op_meta or {"op": "custom", "dtype": dtype.lower()}),
            "logical_bytes": logical_bytes,
            "flops": flops,
            "arithmetic_intensity_flops_per_byte": round(ai, 3),
        },
        "roofline": {
            "dtype": dtype.lower(),
            "peak_bw_eff_gbs": eff_bw,
            "peak_bw_theo_gbs": theo_bw,
            "peak_compute_tf": peak_tf,
            "ridge_point_flops_per_byte": round(ridge, 2) if ridge is not None else None,
            "t_mem_us": round(t_mem_us, 3),
            "t_mem_theo_us": round(t_mem_theo_us, 3),
            "t_comp_us": round(t_comp_us, 3),
            "t_floor_us": round(t_floor_us, 3),
            "regime": regime,
        },
        "headroom": headroom,
    }


def format_floor_markdown(fl: Dict[str, Any]) -> str:
    hw = fl["hardware"]
    wl = fl["workload"]
    rf = fl["roofline"]
    hr = fl.get("headroom")
    lines = [
        f"# Physical Speed-of-Light Floor (`{wl.get('op', 'custom')}`, `{rf['dtype']}`)",
        f"- **Hardware**: `{hw.get('device')}` (`{hw.get('arch')}`, {hw.get('sm_count')} SMs, {hw.get('l2_mib')} MiB L2, "
        f"DRAM eff `{rf['peak_bw_eff_gbs']}` GB/s / theo `{rf['peak_bw_theo_gbs']}` GB/s, peak `{rf['dtype']}`=`{rf['peak_compute_tf']}` TF)",
        "",
        "| Coordinate | Value |",
        "|---|---:|",
        f"| Logical Traffic | {_fmt_num(wl['logical_bytes'] / 1e6, 3, ' MB')} ({_fmt_num(wl['logical_bytes'], 0, ' B')}) |",
        f"| Algorithmic FLOPs | {_fmt_num(wl['flops'] / 1e9, 3, ' GFLOPs')} |",
        f"| Arithmetic Intensity (AI) | {_fmt_num(wl['arithmetic_intensity_flops_per_byte'], 2, ' FLOP/B')} |",
        f"| Hardware Ridge Point | {_fmt_num(rf['ridge_point_flops_per_byte'], 2, ' FLOP/B')} |",
        f"| **`t_mem_us` (eff / theo)** | **{_fmt_num(rf['t_mem_us'], 2, ' us')}** ({_fmt_num(rf['t_mem_theo_us'], 2, ' us')}) |",
        f"| **`t_comp_us`** | **{_fmt_num(rf['t_comp_us'], 2, ' us')}** |",
        f"| **`t_floor_us = max(t_mem, t_comp)`** | **{_fmt_num(rf['t_floor_us'], 2, ' us')}** |",
        f"| **Regime** | **`{rf['regime']}`** |",
    ]
    if hr:
        lines.extend(
            [
                f"| Actual Latency | {_fmt_num(hr.get('actual_us'), 2, ' us')} |",
                f"| **Headroom (`actual_us / t_floor_us`)** | **{_fmt_num(hr.get('time_vs_floor_ratio'), 2, 'x')}** ({_fmt_num(hr.get('sol_efficiency_pct'), 1, '% SoL')}) |",
            ]
        )
        if hr.get("actual_dram_bytes") is not None:
            lines.append(
                f"| **DRAM Traffic Amplification (`actual / logical`)** | **{_fmt_num(hr.get('bytes_amplification_ratio'), 2, 'x')}** "
                f"({_fmt_num(hr['actual_dram_bytes'] / 1e6, 2, ' MB')} vs {_fmt_num(wl['logical_bytes'] / 1e6, 2, ' MB')}) |"
            )
        if hr.get("effective_tflops") is not None:
            lines.append(f"| Effective Compute | {_fmt_num(hr.get('effective_tflops'), 2, ' TF')} |")
        if hr.get("effective_algo_gbs") is not None:
            lines.append(f"| Effective Algorithmic BW | {_fmt_num(hr.get('effective_algo_gbs'), 1, ' GB/s')} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Coordinate Diff & Actionable Gap Diagnosis Engine
# ---------------------------------------------------------------------------
def diagnose_coordinate_gaps(
    ours_sass: Optional[Dict[str, Any]],
    champ_sass: Optional[Dict[str, Any]],
    ours_ncu: Optional[Dict[str, Any]],
    champ_ncu: Optional[Dict[str, Any]],
    ours_name: str,
    champ_name: str,
    hw: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Generate ranked, evidence-backed architectural root-cause gaps."""
    gaps: List[Dict[str, Any]] = []
    sm_count = int((hw or {}).get("sm_count") or HW_SM_COUNT)

    def add_gap(severity: str, category: str, title: str, evidence: str, action: str) -> None:
        gaps.append(
            {
                "severity": severity,
                "category": category,
                "title": title,
                "evidence": evidence,
                "action": action,
            }
        )

    # 1. Register spill check (hard red-line)
    if ours_sass:
        sp = ours_sass["counts"]["spill"]
        st = ours_sass["resources"].get("stack_bytes")
        if sp > 0 or (st is not None and st > 0):
            add_gap(
                "CRITICAL",
                "Register Spill",
                f"{ours_name} has local memory spills (LDL/STL={sp}, STACK={st} B)",
                f"LDL={ours_sass['counts']['ldl']}, STL={ours_sass['counts']['stl']}, regs={ours_sass['resources'].get('registers')}",
                "Reduce live accumulator/fragment footprint or stage through SMEM to hit 0 B stack / 0 spills.",
            )

    # 2. Tensor Core MMA paradigm gap
    if ours_sass and champ_sass:
        o_mma = ours_sass["counts"]["mma"]
        c_mma = champ_sass["counts"]["mma"]
        o_mode = ours_sass["compute_mode"]
        c_mode = champ_sass["compute_mode"]
        if c_mma > 0 and o_mma == 0:
            add_gap(
                "CRITICAL",
                "Compute Paradigm",
                f"{champ_name} uses Tensor Core ({c_mode}), while {ours_name} uses {o_mode}",
                f"{champ_name} MMA={c_mma} ({champ_sass['ratios']['mma_pct']:.1f}%), {ours_name} MMA=0 (FMA={ours_sass['counts']['fma']})",
                "Promote matrix inner loops to sm_120a warp-level `mma.sync` (`HMMA`/`QMMA.SF`/`OMMA.SF`) + `ldmatrix`.",
            )
        elif c_mma > 0 and o_mma > 0:
            o_top = next(iter(ours_sass["mma_variants"].keys()), "")
            c_top = next(iter(champ_sass["mma_variants"].keys()), "")
            if o_top.split(".")[0] != c_top.split(".")[0] or ("SF" in c_top) != ("SF" in o_top):
                add_gap(
                    "CRITICAL",
                    "MMA Instruction Tier",
                    f"Different MMA hardware pipe: {ours_name}={o_top} vs {champ_name}={c_top}",
                    f"{ours_name} ({o_mode}) vs {champ_name} ({c_mode})",
                    "Switch to the higher-throughput sm_120a block-scaled MMA pipe (`kind::mxf8f6f4` QMMA.SF for 2x FP8 or `kind::mxf4nvf4` OMMA.SF for NVFP4).",
                )
            elif champ_sass["ratios"]["mma_pct"] - ours_sass["ratios"]["mma_pct"] >= 3.0:
                add_gap(
                    "HIGH",
                    "MMA Issue Density",
                    f"Lower static MMA density ({ours_sass['ratios']['mma_pct']:.1f}% vs {champ_sass['ratios']['mma_pct']:.1f}%)",
                    f"MMA/total: {ours_name} {o_mma}/{ours_sass['total_insts']} vs {champ_name} {c_mma}/{champ_sass['total_insts']}; "
                    f"int/addr={ours_sass['ratios']['int_addr_pct']:.1f}% vs {champ_sass['ratios']['int_addr_pct']:.1f}%",
                    "Hoist address math / unroll K-slice / eliminate redundant predicates & conversions around MMA loops.",
                )

        # 3. TMA vs LDGSTS vs LDG copy paradigm
        o_tma = ours_sass["counts"]["tma"]
        c_tma = champ_sass["counts"]["tma"]
        if c_tma > 0 and o_tma == 0:
            add_gap(
                "HIGH",
                "Async Copy / TMA",
                f"{champ_name} uses Blackwell TMA ({c_tma} UTMA* insts), while {ours_name} uses {ours_sass['copy_mode']}",
                f"{champ_name}: UTMALDG={champ_sass['counts']['utmaldg']}, LDGSTS={champ_sass['counts']['ldgsts']}, LDG={champ_sass['counts']['ldg']} | "
                f"{ours_name}: UTMALDG=0, LDGSTS={ours_sass['counts']['ldgsts']}, LDG={ours_sass['counts']['ldg']}",
                "Adopt `cp.async.bulk.tensor` (TMA + mbarrier) to offload tile address calculation, bounds predication, and swizzling from warp ALU/LSU pipes.",
            )
        elif champ_sass["counts"]["ldgsts"] > 0 and ours_sass["counts"]["ldgsts"] == 0 and o_tma == 0:
            add_gap(
                "HIGH",
                "Async Copy Pipeline",
                f"{champ_name} uses async `LDGSTS` ({champ_sass['counts']['ldgsts']}), while {ours_name} uses synchronous `LDG` ({ours_sass['counts']['ldg']})",
                f"{ours_name} LDG={ours_sass['counts']['ldg']} (LDG.128={ours_sass['counts']['ldg_128']}), STS={ours_sass['counts']['sts']}",
                "Replace synchronous LDG+STS with 128-bit `cp.async` (`LDGSTS.E.BYPASS.128`) multi-stage pipelining.",
            )

        # 4. LDSM vs LDS shared load gap
        if champ_sass["counts"]["ldsm"] > 0 and ours_sass["counts"]["ldsm"] == 0:
            add_gap(
                "MEDIUM",
                "Shared Matrix Load",
                f"{champ_name} uses `LDSM` ({champ_sass['counts']['ldsm']}), while {ours_name} uses plain `LDS` ({ours_sass['counts']['lds']})",
                f"LDSM/LDS ratio: {champ_name}={champ_sass['ratios']['ldsm_to_lds_ratio']} vs {ours_name}=0",
                "Use `ldmatrix` (`LDSM.16.M88.4`) with swizzled SMEM layout to cut shared-load instruction count by up to 4x.",
            )

        # 5. Synchronization / Shuffle overhead
        if ours_sass["ratios"]["sync_pct"] - champ_sass["ratios"]["sync_pct"] >= 3.0:
            add_gap(
                "MEDIUM",
                "Sync & Shuffle Overhead",
                f"Higher sync/shuffle instruction ratio ({ours_sass['ratios']['sync_pct']:.1f}% vs {champ_sass['ratios']['sync_pct']:.1f}%)",
                f"{ours_name}: SHFL={ours_sass['counts']['shfl']}, BAR={ours_sass['counts']['bar']}, DEPBAR={ours_sass['counts']['depbar']} | "
                f"{champ_name}: SHFL={champ_sass['counts']['shfl']}, BAR={champ_sass['counts']['bar']}, DEPBAR={champ_sass['counts']['depbar']}",
                "Reduce warp-level reductions / CTA barrier frequency or fuse epilogue reductions.",
            )

    # 6. NCU Hardware Counter Gaps
    if ours_ncu and champ_ncu:
        o_dur = ours_ncu.get("duration_us")
        c_dur = champ_ncu.get("duration_us")
        o_tp = ours_ncu.get("tensor_pipe_cycles_pct")
        c_tp = champ_ncu.get("tensor_pipe_cycles_pct")
        if o_tp is not None and c_tp is not None and (c_tp - o_tp) >= 5.0:
            add_gap(
                "HIGH",
                "Tensor Pipe Utilization",
                f"Tensor Pipe active cycles lag by {c_tp - o_tp:.1f} pp ({o_tp:.1f}% vs {c_tp:.1f}%)",
                f"SM throughput: {ours_name}={_fmt_num(ours_ncu.get('sm_throughput_pct'), 1, '%')} vs {champ_name}={_fmt_num(champ_ncu.get('sm_throughput_pct'), 1, '%')}",
                "Close the stall/pipeline bubble preventing Tensor Core issue saturation (check warp stalls & pipeline stages).",
            )

        o_bw = ours_ncu.get("dram_bw_gbs")
        c_bw = champ_ncu.get("dram_bw_gbs")
        if o_bw is not None and c_bw is not None and c_bw > 100.0 and o_bw < c_bw * 0.85:
            add_gap(
                "HIGH",
                "DRAM Bandwidth",
                f"Effective DRAM BW is {o_bw:.1f} GB/s vs champion {c_bw:.1f} GB/s ({o_bw / c_bw * 100:.1f}%)",
                f"DRAM bytes: {ours_name}={_fmt_num((ours_ncu.get('dram_bytes') or 0)/1e6, 2, ' MB')} vs {champ_name}={_fmt_num((champ_ncu.get('dram_bytes') or 0)/1e6, 2, ' MB')}; "
                f"DRAM%={_fmt_num(ours_ncu.get('dram_throughput_pct'), 1, '%')} vs {_fmt_num(champ_ncu.get('dram_throughput_pct'), 1, '%')}",
                "Increase concurrent memory requests in flight (more active warps/CTAs, 128-bit vectorized loads, eliminate redundant DRAM traffic or extra reduction passes).",
            )

        o_bytes = ours_ncu.get("dram_bytes")
        c_bytes = champ_ncu.get("dram_bytes")
        if o_bytes and c_bytes and o_bytes > c_bytes * 1.15:
            add_gap(
                "HIGH",
                "Excess DRAM Traffic",
                f"{ours_name} moves {o_bytes / c_bytes:.2f}x more DRAM bytes ({o_bytes/1e6:.2f} MB vs {c_bytes/1e6:.2f} MB)",
                f"L2 hit rate: {ours_name}={_fmt_num(ours_ncu.get('l2_hit_rate_pct'), 1, '%')} vs {champ_name}={_fmt_num(champ_ncu.get('l2_hit_rate_pct'), 1, '%')}",
                "Improve L2 tile reuse (swizzled CTA rasterization / persistent tiles / larger tile K-reuse) or fuse split-K/epilogue passes.",
            )

        # Occupancy & Wave quantization on active GPU SM count
        o_grid = ours_ncu["launch"].get("grid_size")
        c_grid = champ_ncu["launch"].get("grid_size")
        o_waves = ours_ncu["launch"].get("waves_per_sm")
        c_waves = champ_ncu["launch"].get("waves_per_sm")
        if o_grid is not None and sm_count > 0 and o_grid < sm_count:
            add_gap(
                "HIGH",
                "SM Under-Subscription",
                f"Grid has only {o_grid} CTAs on {sm_count} SMs ({o_grid/sm_count*100:.1f}% SMs active)",
                f"Waves/SM: {ours_name}={o_waves} vs {champ_name}={c_waves} (grid={c_grid})",
                f"Use Split-K / Split-KV / finer head-or-tile partitioning to saturate all {sm_count} SMs.",
            )
        elif o_waves is not None and c_waves is not None:
            o_frac = o_waves - math.floor(o_waves)
            if o_waves > 1.0 and 0.01 < o_frac < 0.35 and (o_dur and c_dur and o_dur > c_dur * 1.01):
                add_gap(
                    "MEDIUM",
                    "Wave Quantization Tail",
                    f"Partial tail wave on {sm_count} SMs: {ours_name} runs {o_waves:.2f} waves/SM vs {champ_name} {c_waves:.2f}",
                    f"Grid: {ours_name}={o_grid} vs {champ_name}={c_grid}; Occupancy={_fmt_num(ours_ncu.get('achieved_occupancy_pct'), 1, '%')} vs {_fmt_num(champ_ncu.get('achieved_occupancy_pct'), 1, '%')}",
                    f"Use persistent CTA scheduling (exact multiples of {sm_count} CTAs) or tune tile dimensions to avoid partial-wave tail.",
                )

        # Register / Occupancy gap
        o_occ = ours_ncu.get("achieved_occupancy_pct")
        c_occ = champ_ncu.get("achieved_occupancy_pct")
        if o_occ is not None and c_occ is not None and (c_occ - o_occ) >= 8.0:
            add_gap(
                "MEDIUM",
                "Occupancy Limit",
                f"Achieved occupancy is {o_occ:.1f}% vs {champ_name} {c_occ:.1f}% (limited by {ours_ncu['launch'].get('occupancy_limiter')})",
                f"Regs/thr: {ours_name}={ours_ncu['launch'].get('registers_per_thread')} vs {champ_name}={champ_ncu['launch'].get('registers_per_thread')}; "
                f"SMEM: {ours_name}={ours_ncu['launch'].get('total_smem_bytes')} B vs {champ_name}={champ_ncu['launch'].get('total_smem_bytes')} B",
                f"Relieve the '{ours_ncu['launch'].get('occupancy_limiter')}' occupancy cap to hide memory/scoreboard latency.",
            )

        # Dominant Warp Stall deltas
        o_stalls = ours_ncu.get("stalls_pct", {})
        c_stalls = champ_ncu.get("stalls_pct", {})
        stall_hints = {
            "long_scoreboard": "Global/TMA/L2 latency exposed — increase pipeline stages, prefetch distance, active warps, or switch to TMA/128-bit vectorized loads.",
            "short_scoreboard": "Shared memory (LDS/LDSM) or ALU dependency latency exposed — interleave MMA with LDSM/LDS and double-buffer fragments.",
            "mio_throttle": "Shared memory / MIO queue congested — eliminate SMEM bank conflicts (swizzle), use LDSM.4 instead of scalar LDS, or reduce SF/tile reloads.",
            "wait": "Fixed-latency execution dependency (`wait`) — unroll inner loop and interleave independent accumulator tiles so instructions don't stall on back-to-back dependencies.",
            "barrier": "CTA barrier imbalance — overlap async copy/epilogue with compute or adopt warp specialization / asynchronous mbarriers.",
            "lg_throttle": "LSU global/local queue full — widen loads to 128-bit (`LDG.E.128`) or offload to TMA (`UTMALDG`).",
            "math_pipe_throttle": "Math pipe saturated (often good for compute-bound kernels; check if redundant FMA/ALU/conversion instructions can be eliminated).",
        }
        stall_deltas = []
        for reason, o_v in o_stalls.items():
            if reason == "selected":
                continue
            c_v = c_stalls.get(reason, 0.0)
            if o_v - c_v >= 4.0 and o_v >= 8.0:
                stall_deltas.append((o_v - c_v, reason, o_v, c_v))
        stall_deltas.sort(reverse=True)
        for delta, reason, o_v, c_v in stall_deltas[:2]:
            add_gap(
                "HIGH" if delta >= 10.0 else "MEDIUM",
                f"Warp Stall ({reason})",
                f"Stall `{reason}` is +{delta:.1f} pp higher ({o_v:.1f}% vs {c_v:.1f}%)",
                f"Top stalls ({ours_name}): "
                + ", ".join(f"{x['reason']}={x['pct']:.1f}%" for x in ours_ncu["top_stalls"][:3]),
                stall_hints.get(reason, "Reduce dominant warp stall source."),
            )

    if not gaps:
        add_gap(
            "INFO",
            "Near Parity",
            f"{ours_name} is structurally close to {champ_name} across parsed SASS/NCU coordinates",
            "No single architectural gap exceeded alert thresholds; remaining difference is likely fine-grained scheduling, epilogue fusion, or clock/L2 tail effects.",
            "Inspect per-line SASS wait barriers / register bank reuse or persistent scheduling for the final 1–3%.",
        )

    sev_rank = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "INFO": 3}
    gaps.sort(key=lambda g: sev_rank.get(g["severity"], 9))
    return gaps


# ---------------------------------------------------------------------------
# Markdown Formatters
# ---------------------------------------------------------------------------
def format_sass_markdown(s: Dict[str, Any], title: Optional[str] = None) -> str:
    c = s["counts"]
    r = s["ratios"]
    res = s["resources"]
    fp = s.get("sass_fingerprint") or {}
    lines = [
        f"## {title or s['demangled']}",
        f"- **Symbol**: `{s['symbol']}` (`{s['arch']}`)",
        f"- **Paradigm**: `{s['compute_mode']}` | **Copy**: `{s['copy_mode']}`",
        f"- **SASS Fingerprint**: `{fp.get('signature', 'n/a')}` (warp_spec=`{fp.get('has_warp_spec')}`)",
        f"- **Resources**: Regs=`{res.get('registers')}` | Stack=`{res.get('stack_bytes')}` B | Static SMEM=`{res.get('static_smem_bytes')}` B | Local=`{res.get('local_bytes')}` B | Spills (LDL+STL)=`{c['spill']}`",
        "",
        "| Category | Count | % Total | Breakdown / Notes |",
        "|---|---:|---:|---|",
        f"| **Total Instructions** | {s['total_insts']} | 100.0% | Predicated: {s['predicated_insts']} |",
        f"| **Tensor Core MMA** | {c['mma']} | {r['mma_pct']:.2f}% | {s['mma_variants'] or '-'} |",
        f"| **Scalar/Vec FMA / FP** | {c['fma']} / {c['fp_math']} | {r['fma_pct']:.2f}% / {r['fp_math_pct']:.2f}% | MUFU={c['mufu']} |",
        f"| **TMA (UTMA*)** | {c['tma']} | {r['tma_pct']:.2f}% | UTMALDG={c['utmaldg']}, UTMASTG={c['utmastg']}, UTMACCTL={c['utmacctl']} |",
        f"| **Global Load (LDG)** | {c['ldg']} | {100.0*c['ldg']/max(s['total_insts'],1):.2f}% | LDG.128={c['ldg_128']}, LDG.64={c['ldg_64']}, Narrow={c['ldg_narrow']} |",
        f"| **Async Copy (LDGSTS)** | {c['ldgsts']} | {100.0*c['ldgsts']/max(s['total_insts'],1):.2f}% | cp.async global->shared |",
        f"| **Shared Load (LDSM / LDS)** | {c['ldsm']} / {c['lds']} | {100.0*(c['ldsm']+c['lds'])/max(s['total_insts'],1):.2f}% | LDSM/LDS={r['ldsm_to_lds_ratio']} |",
        f"| **Stores (STG / STS)** | {c['stg']} / {c['sts']} | {100.0*(c['stg']+c['sts'])/max(s['total_insts'],1):.2f}% | STG.128={c['stg_128']}, STS.128={c['sts_128']} |",
        f"| **Sync & Shuffle** | {c['shfl']+c['bar_sync']+c['depbar']} | {r['sync_pct']:.2f}% | SHFL={c['shfl']}, BAR={c['bar']} (all sync={c['bar_sync']}), DEPBAR={c['depbar']} |",
        f"| **Conversions & Pack** | {c['conv_pack']} | {r['conv_pct']:.2f}% | F2FP={c['f2fp']}, I2F={c['i2f']}, F2I={c['f2i']}, PRMT={c['prmt']} |",
        f"| **Spills (LDL / STL)** | {c['spill']} | {r['spill_pct']:.2f}% | LDL={c['ldl']}, STL={c['stl']} |",
        "",
        "**Top Opcodes**: " + ", ".join(f"`{x['opcode']}` ({x['count']}, {x['pct']}%)" for x in s["top_opcodes"][:10]),
    ]
    return "\n".join(lines)


def format_diff_markdown(report: Dict[str, Any]) -> str:
    ours_name = report["ours_name"]
    champ_name = report["champ_name"]
    osass = report.get("ours", {}).get("sass")
    csass = report.get("champion", {}).get("sass")
    oncu = report.get("ours", {}).get("ncu")
    cncu = report.get("champion", {}).get("ncu")
    derived = report.get("derived", {})
    hw = report.get("hardware", {})
    pfloor = report.get("physical_floor")
    sm_count = hw.get("sm_count", HW_SM_COUNT)

    lines: List[str] = [
        f"# White-Box SASS + NCU Coordinate Diff: `{ours_name}` vs `{champ_name}`",
        f"- Generated: `{report['timestamp']}` | Target GPU: `{hw.get('device', 'GPU')}` (`{hw.get('arch', 'sm')}`, "
        f"{sm_count} SMs, {hw.get('l2_mib', 'n/a')} MiB L2, {hw.get('dram_bw_gbs', hw.get('dram_theo_gbs', 'n/a'))} GB/s peak)",
        "",
    ]

    # Optional Section 0: Physical Speed-of-Light Floor Anchor
    if pfloor:
        rf = pfloor.get("roofline", {})
        wl = pfloor.get("workload", {})
        t_fl = rf.get("t_floor_us")
        log_b = wl.get("logical_bytes")
        o_dur = oncu.get("duration_us") if oncu else None
        c_dur = cncu.get("duration_us") if cncu else None
        o_b = oncu.get("dram_bytes") if oncu else None
        c_b = cncu.get("dram_bytes") if cncu else None
        lines.extend(
            [
                "## 0. Physical Speed-of-Light Floor Anchor",
                "",
                f"| Coordinate | Physical Floor (`{rf.get('regime')}`) | {ours_name} | {champ_name} |",
                "|---|---:|---:|---:|",
                f"| **Latency (`t_floor` / actual)** | **{_fmt_num(t_fl, 2, ' us')}** (`mem={_fmt_num(rf.get('t_mem_us'), 2)}`, `comp={_fmt_num(rf.get('t_comp_us'), 2)}`) | "
                f"{_fmt_num(o_dur, 2, ' us')} ({_fmt_ratio(o_dur, t_fl)} floor) | {_fmt_num(c_dur, 2, ' us')} ({_fmt_ratio(c_dur, t_fl)} floor) |",
                f"| **Speed-of-Light Efficiency** | 100.0% | "
                f"{_fmt_num((t_fl / o_dur * 100.0) if (t_fl and o_dur) else None, 1, '%')} | "
                f"{_fmt_num((t_fl / c_dur * 100.0) if (t_fl and c_dur) else None, 1, '%')} |",
                f"| **DRAM Traffic vs Logical Floor** | {_fmt_num((log_b / 1e6) if log_b else None, 2, ' MB')} (1.00x) | "
                f"{_fmt_num((o_b / 1e6) if o_b else None, 2, ' MB')} ({_fmt_ratio(o_b, log_b)}) | "
                f"{_fmt_num((c_b / 1e6) if c_b else None, 2, ' MB')} ({_fmt_ratio(c_b, log_b)}) |",
                f"| AI / Hardware Ridge Point | {_fmt_num(wl.get('arithmetic_intensity_flops_per_byte'), 2)} / {_fmt_num(rf.get('ridge_point_flops_per_byte'), 2)} FLOP/B | - | - |",
                "",
            ]
        )

    # Section 1: NCU Hardware Coordinates
    if oncu or cncu:
        lines.extend(
            [
                "## 1. NCU Hardware Coordinates & Launch Geometry",
                "",
                f"| Metric | {ours_name} | {champ_name} | Delta (Ours - Champ) | Ratio |",
                "|---|---:|---:|---:|---:|",
            ]
        )

        def ncu_row(label: str, ov: Optional[float], cv: Optional[float], dec: int = 2, suf: str = "") -> None:
            lines.append(
                f"| {label} | {_fmt_num(ov, dec, suf)} | {_fmt_num(cv, dec, suf)} | {_fmt_delta(ov, cv, dec, suf)} | {_fmt_ratio(ov, cv)} |"
            )

        o_dur = oncu.get("duration_us") if oncu else None
        c_dur = cncu.get("duration_us") if cncu else None
        ncu_row("**Kernel Duration**", o_dur, c_dur, 2, " us")
        if derived.get("ours_tflops") is not None or derived.get("champ_tflops") is not None:
            ncu_row("**Effective Compute**", derived.get("ours_tflops"), derived.get("champ_tflops"), 2, " TF")
        if derived.get("ours_algo_gbs") is not None or derived.get("champ_algo_gbs") is not None:
            ncu_row("**Algorithmic BW**", derived.get("ours_algo_gbs"), derived.get("champ_algo_gbs"), 1, " GB/s")
        ncu_row("SM Throughput (% Peak)", oncu.get("sm_throughput_pct") if oncu else None, cncu.get("sm_throughput_pct") if cncu else None, 2, "%")
        ncu_row("Tensor Pipe Active (% Peak)", oncu.get("tensor_pipe_cycles_pct") if oncu else None, cncu.get("tensor_pipe_cycles_pct") if cncu else None, 2, "%")
        ncu_row("FMA Pipe Active (% Peak)", oncu.get("fma_pipe_cycles_pct") if oncu else None, cncu.get("fma_pipe_cycles_pct") if cncu else None, 2, "%")
        ncu_row("DRAM Throughput (% Peak)", oncu.get("dram_throughput_pct") if oncu else None, cncu.get("dram_throughput_pct") if cncu else None, 2, "%")
        ncu_row("Effective DRAM BW", oncu.get("dram_bw_gbs") if oncu else None, cncu.get("dram_bw_gbs") if cncu else None, 1, " GB/s")
        ncu_row(
            "DRAM Traffic",
            (oncu["dram_bytes"] / 1e6) if (oncu and oncu.get("dram_bytes") is not None) else None,
            (cncu["dram_bytes"] / 1e6) if (cncu and cncu.get("dram_bytes") is not None) else None,
            2,
            " MB",
        )
        ncu_row("L2 Throughput (% Peak)", oncu.get("l2_throughput_pct") if oncu else None, cncu.get("l2_throughput_pct") if cncu else None, 2, "%")
        ncu_row("L2 Sector Hit Rate", oncu.get("l2_hit_rate_pct") if oncu else None, cncu.get("l2_hit_rate_pct") if cncu else None, 2, "%")
        ncu_row("L1TEX Hit Rate", oncu.get("l1_hit_rate_pct") if oncu else None, cncu.get("l1_hit_rate_pct") if cncu else None, 2, "%")
        ncu_row("Achieved Occupancy", oncu.get("achieved_occupancy_pct") if oncu else None, cncu.get("achieved_occupancy_pct") if cncu else None, 2, "%")
        ncu_row(
            "Dynamic Warp Insts (M)",
            (oncu["inst_executed"] / 1e6) if (oncu and oncu.get("inst_executed") is not None) else None,
            (cncu["inst_executed"] / 1e6) if (cncu and cncu.get("inst_executed") is not None) else None,
            2,
            " M",
        )

        ol = oncu["launch"] if oncu else {}
        cl = cncu["launch"] if cncu else {}
        lines.extend(
            [
                f"| Grid / Block | `{oncu['grid_size_str'] if oncu else 'n/a'}` / `{oncu['block_size_str'] if oncu else 'n/a'}` ({ol.get('grid_size')} CTAs) | "
                f"`{cncu['grid_size_str'] if cncu else 'n/a'}` / `{cncu['block_size_str'] if cncu else 'n/a'}` ({cl.get('grid_size')} CTAs) | - | - |",
                f"| Waves / SM ({sm_count} SMs) | {_fmt_num(ol.get('waves_per_sm'), 2)} | {_fmt_num(cl.get('waves_per_sm'), 2)} | {_fmt_delta(ol.get('waves_per_sm'), cl.get('waves_per_sm'), 2)} | {_fmt_ratio(ol.get('waves_per_sm'), cl.get('waves_per_sm'))} |",
                f"| Regs / Thread | {ol.get('registers_per_thread', 'n/a')} | {cl.get('registers_per_thread', 'n/a')} | {_fmt_delta(ol.get('registers_per_thread'), cl.get('registers_per_thread'), 0)} | - |",
                f"| SMEM / Block (Static+Dyn) | {ol.get('total_smem_bytes', 'n/a')} B ({ol.get('static_smem_bytes', 0)}+{ol.get('dynamic_smem_bytes', 0)}) | "
                f"{cl.get('total_smem_bytes', 'n/a')} B ({cl.get('static_smem_bytes', 0)}+{cl.get('dynamic_smem_bytes', 0)}) | - | - |",
                f"| Occupancy Limiter | `{ol.get('occupancy_limiter', 'n/a')}` | `{cl.get('occupancy_limiter', 'n/a')}` | - | - |",
                "",
            ]
        )

        # Warp Stall Table
        lines.extend(
            [
                "### Warp Stall Breakdown (% of Active Warp Cycles)",
                "",
                f"| Stall Reason | {ours_name} | {champ_name} | Delta (pp) |",
                "|---|---:|---:|---:|",
            ]
        )
        all_reasons = sorted(
            set((oncu.get("stalls_pct") or {}).keys()) | set((cncu.get("stalls_pct") or {}).keys()),
            key=lambda k: max((oncu.get("stalls_pct") or {}).get(k, 0.0), (cncu.get("stalls_pct") or {}).get(k, 0.0)),
            reverse=True,
        )
        for reason in all_reasons:
            ov = (oncu.get("stalls_pct") or {}).get(reason) if oncu else None
            cv = (cncu.get("stalls_pct") or {}).get(reason) if cncu else None
            if (ov or 0.0) < 0.1 and (cv or 0.0) < 0.1:
                continue
            lines.append(f"| `{reason}` | {_fmt_num(ov, 2, '%')} | {_fmt_num(cv, 2, '%')} | {_fmt_delta(ov, cv, 2, ' pp')} |")
        lines.append("")

    # Section 2: SASS Instruction Mix Diff
    if osass or csass:
        lines.extend(
            [
                "## 2. Static SASS Instruction Mix & Microarchitectural Ratios",
                "",
                f"- **{ours_name}**: `{osass['symbol'] if osass else 'n/a'}` | `{osass['compute_mode'] if osass else 'n/a'}` | `{osass['copy_mode'] if osass else 'n/a'}`",
                f"- **{champ_name}**: `{csass['symbol'] if csass else 'n/a'}` | `{csass['compute_mode'] if csass else 'n/a'}` | `{csass['copy_mode'] if csass else 'n/a'}`",
                "",
                f"| SASS Metric | {ours_name} | {champ_name} | Delta | Ratio |",
                "|---|---:|---:|---:|---:|",
            ]
        )

        oc = osass["counts"] if osass else {}
        cc = csass["counts"] if csass else {}
        orr = osass["ratios"] if osass else {}
        crr = csass["ratios"] if csass else {}

        def sass_row(label: str, ov: Optional[float], cv: Optional[float], dec: int = 0, suf: str = "") -> None:
            lines.append(
                f"| {label} | {_fmt_num(ov, dec, suf)} | {_fmt_num(cv, dec, suf)} | {_fmt_delta(ov, cv, dec, suf)} | {_fmt_ratio(ov, cv)} |"
            )

        sass_row("Total Static Instructions", osass["total_insts"] if osass else None, csass["total_insts"] if csass else None)
        sass_row("**MMA Total**", oc.get("mma"), cc.get("mma"))
        sass_row("**MMA Density (%)**", orr.get("mma_pct"), crr.get("mma_pct"), 2, "%")
        sass_row("FMA (FFMA/HFMA2/DFMA)", oc.get("fma"), cc.get("fma"))
        sass_row("**TMA (UTMA*)**", oc.get("tma"), cc.get("tma"))
        sass_row("LDG (Total / LDG.128)", oc.get("ldg"), cc.get("ldg"))
        sass_row("  └ LDG.E.128", oc.get("ldg_128"), cc.get("ldg_128"))
        sass_row("LDGSTS (cp.async)", oc.get("ldgsts"), cc.get("ldgsts"))
        sass_row("LDSM (ldmatrix)", oc.get("ldsm"), cc.get("ldsm"))
        sass_row("LDS / STS", oc.get("lds"), cc.get("lds"))
        sass_row("  └ STS", oc.get("sts"), cc.get("sts"))
        sass_row("STG (Global Store)", oc.get("stg"), cc.get("stg"))
        sass_row("SHFL (Warp Shuffle)", oc.get("shfl"), cc.get("shfl"))
        sass_row("BAR / Sync (BAR+WARPSYNC+SYNCS)", oc.get("bar_sync"), cc.get("bar_sync"))
        sass_row("DEPBAR", oc.get("depbar"), cc.get("depbar"))
        sass_row("Conversions (F2FP+I2F+F2I+PRMT)", oc.get("conv_pack"), cc.get("conv_pack"))
        sass_row("Integer / Address ALU", oc.get("int_addr"), cc.get("int_addr"))
        sass_row("**Spills (LDL + STL)**", oc.get("spill"), cc.get("spill"))
        sass_row("ELF Registers / Thread", (osass["resources"].get("registers") if osass else None), (csass["resources"].get("registers") if csass else None))
        sass_row("ELF Stack Frame (Bytes)", (osass["resources"].get("stack_bytes") if osass else None), (csass["resources"].get("stack_bytes") if csass else None))
        lines.append("")
        if osass:
            lines.append(f"- **{ours_name} MMA variants**: `{osass['mma_variants'] or 'none'}` | **Fingerprint**: `{(osass.get('sass_fingerprint') or {}).get('signature', 'n/a')}`")
        if csass:
            lines.append(f"- **{champ_name} MMA variants**: `{csass['mma_variants'] or 'none'}` | **Fingerprint**: `{(csass.get('sass_fingerprint') or {}).get('signature', 'n/a')}`")
        fp_diff = report.get("sass_fingerprint_diff")
        if fp_diff:
            lines.append(
                f"- **Structural Fingerprint Diff**: `same_paradigm={fp_diff['same_paradigm']}`, "
                f"`l1_dist={fp_diff['l1_bucket_distance']}`, `cos={fp_diff['cosine_similarity']}`"
            )
        lines.append("")

    # Section 3: Actionable Gaps
    lines.extend(["## 3. Actionable Architectural Gaps (Ranked Root Causes)", ""])
    for idx, g in enumerate(report.get("actionable_gaps", []), 1):
        lines.append(f"{idx}. **[{g['severity']}] {g['category']} — {g['title']}**")
        lines.append(f"   - *Evidence*: {g['evidence']}")
        lines.append(f"   - *Action*: {g['action']}")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def _cmd_list_symbols(args: argparse.Namespace) -> int:
    syms = list_binary_symbols(args.binary, args.filter)
    if args.json:
        print(json.dumps(syms, indent=2))
        return 0
    print(f"Found {len(syms)} CUDA kernel symbol(s) in {args.binary}:")
    for i, s in enumerate(syms):
        r = s["resources"]
        r_str = (
            f"REG={r.get('REG','-')} STACK={r.get('STACK','-')} SMEM={r.get('SHARED','-')} LOCAL={r.get('LOCAL','-')}"
            if r
            else "no res-usage"
        )
        print(f"  [{i:2d}] {s['symbol']}")
        if s["demangled"] != s["symbol"]:
            print(f"       demangled: {s['demangled']}")
        print(f"       resources: {r_str}")
    return 0


def _cmd_sass(args: argparse.Namespace) -> int:
    sass_text, resolved_sym, res_usage = dump_sass_text(
        binary_path=args.binary,
        sass_file=args.sass_file,
        symbol=args.symbol,
        use_nvdisasm=args.nvdisasm,
    )
    summary = analyze_sass(
        sass_text=sass_text,
        symbol_query=resolved_sym or args.symbol,
        res_usage=res_usage,
        source_label=args.binary or args.sass_file or "",
    )
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = format_sass_markdown(summary, title=args.name)
    if args.md_out:
        Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md_out).write_text(md + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(md)
    return 0


def _cmd_ncu(args: argparse.Namespace) -> int:
    if args.csv_in:
        csv_text = Path(args.csv_in).read_text(encoding="utf-8", errors="replace")
    elif args.cmd:
        csv_text = run_ncu_capture(
            cmd_str=args.cmd,
            kernel_regex=args.kernel_regex,
            launch_skip=args.launch_skip,
            launch_count=args.launch_count,
            lock_file=None if args.no_lock else args.lock_file,
            cache_control=args.cache_control,
            csv_out=args.csv_out,
        )
    else:
        raise ValueError("Provide either --cmd or --csv-in")

    records = parse_ncu_csv(csv_text)
    if args.filter:
        rx = re.compile(args.filter, re.IGNORECASE)
        records = [r for r in records if rx.search(r["kernel_name"])]

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(records, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(records, indent=2))
    else:
        for r in records:
            print(f"=== [{r['id']}] {r['kernel_name']} ===")
            print(
                f"  Duration: {_fmt_num(r['duration_us'], 2, ' us')} | SM%: {_fmt_num(r['sm_throughput_pct'], 1, '%')} | "
                f"Tensor%: {_fmt_num(r['tensor_pipe_cycles_pct'], 1, '%')} | DRAM: {_fmt_num(r['dram_bw_gbs'], 1, ' GB/s')} ({_fmt_num(r['dram_throughput_pct'], 1, '%')})"
            )
            l = r["launch"]
            print(
                f"  Grid={r['grid_size_str']} ({l['grid_size']}) Block={r['block_size_str']} ({l['block_size']}) | "
                f"Waves/SM={l['waves_per_sm']} | Regs={l['registers_per_thread']} | SMEM={l['total_smem_bytes']} B | "
                f"Occ={_fmt_num(r['achieved_occupancy_pct'], 1, '%')} (lim={l['occupancy_limiter']})"
            )
            st = ", ".join(f"{x['reason']}={x['pct']:.1f}%" for x in r["top_stalls"][:5])
            print(f"  Top Stalls: {st}")
    return 0


def _load_side(
    prefix: str,
    args: argparse.Namespace,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    sass_obj: Optional[Dict[str, Any]] = None
    ncu_obj: Optional[Dict[str, Any]] = None

    bpath = getattr(args, f"{prefix}_bin")
    sfile = getattr(args, f"{prefix}_sass")
    sym = getattr(args, f"{prefix}_symbol")
    use_nv = getattr(args, f"{prefix}_nvdisasm")
    if bpath or sfile:
        stext, rsym, rusage = dump_sass_text(
            binary_path=bpath,
            sass_file=sfile,
            symbol=sym,
            use_nvdisasm=use_nv,
        )
        sass_obj = analyze_sass(
            sass_text=stext,
            symbol_query=rsym or sym,
            res_usage=rusage,
            source_label=bpath or sfile or "",
        )

    ncu_csv = getattr(args, f"{prefix}_ncu_csv")
    ncu_cmd = getattr(args, f"{prefix}_ncu_cmd")
    ncu_filter = getattr(args, f"{prefix}_ncu_filter")
    ncu_idx = getattr(args, f"{prefix}_ncu_idx")
    if ncu_csv:
        csv_text = Path(ncu_csv).read_text(encoding="utf-8", errors="replace")
        recs = parse_ncu_csv(csv_text)
        ncu_obj = select_ncu_record(recs, ncu_filter, ncu_idx)
    elif ncu_cmd:
        csv_text = run_ncu_capture(
            cmd_str=ncu_cmd,
            kernel_regex=getattr(args, f"{prefix}_ncu_kernel") or ncu_filter,
            launch_skip=getattr(args, f"{prefix}_ncu_skip"),
            launch_count=getattr(args, f"{prefix}_ncu_count"),
            lock_file=None if args.no_lock else args.lock_file,
            cache_control=args.cache_control,
            csv_out=getattr(args, f"{prefix}_ncu_csv_out"),
        )
        recs = parse_ncu_csv(csv_text)
        ncu_obj = select_ncu_record(recs, ncu_filter, ncu_idx)

    return sass_obj, ncu_obj


def _extract_actual_from_ncu_json(path: str, idx: int = -1) -> Tuple[Optional[float], Optional[float]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rec: Optional[Dict[str, Any]] = None
    if isinstance(data, list) and data:
        rec = data[idx]
    elif isinstance(data, dict):
        if "duration_us" in data:
            rec = data
        elif isinstance(data.get("ours"), dict) and isinstance(data["ours"].get("ncu"), dict):
            rec = data["ours"]["ncu"]
    if not isinstance(rec, dict):
        return None, None
    return _safe_float(rec.get("duration_us")), _safe_float(rec.get("dram_bytes"))


def _cmd_floor(args: argparse.Namespace) -> int:
    overrides = {
        "device": args.device_name,
        "arch": args.arch,
        "sm_count": args.sm_count,
        "l2_mib": args.l2_mib,
        "dram_bw_gbs": args.dram_bw_gbs,
        "dram_bw_eff_gbs": args.dram_bw_eff_gbs,
        "peak_fp32_tf": args.peak_fp32_tf,
        "peak_bf16_tf": args.peak_bf16_tf,
        "peak_fp16_tf": args.peak_fp16_tf,
        "peak_fp8_tf": args.peak_fp8_tf,
        "peak_fp4_tf": args.peak_fp4_tf,
    }
    hw = resolve_hw_profile(
        preset=args.hw_preset,
        profile_path=args.hw_profile,
        auto_gpu=args.auto_gpu,
        lock_file=None if args.no_lock else args.lock_file,
        overrides=overrides,
    )
    logical_bytes, flops, op_meta = _derive_op_workload(
        op=args.op,
        dtype=args.dtype,
        bytes_val=args.bytes,
        flops_val=args.flops,
        m=args.m,
        n=args.n,
        k=args.k,
        out_dtype=args.out_dtype,
        b=args.b,
        hq=args.hq,
        hkv=args.hkv,
        q_len=args.q_len,
        kv_len=args.kv_len,
        d=args.d,
        causal=args.causal,
    )

    actual_us = args.actual_us
    actual_bytes = args.actual_bytes
    if args.ncu_json:
        j_us, j_b = _extract_actual_from_ncu_json(args.ncu_json, args.ncu_idx)
        if actual_us is None:
            actual_us = j_us
        if actual_bytes is None:
            actual_bytes = j_b
    elif args.ncu_csv:
        recs = parse_ncu_csv(Path(args.ncu_csv).read_text(encoding="utf-8", errors="replace"))
        rec = select_ncu_record(recs, args.ncu_filter, args.ncu_idx)
        if actual_us is None:
            actual_us = rec.get("duration_us")
        if actual_bytes is None:
            actual_bytes = rec.get("dram_bytes")

    report = compute_physical_floor(
        hw=hw,
        logical_bytes=logical_bytes,
        flops=flops,
        dtype=args.dtype,
        op_meta=op_meta,
        actual_us=actual_us,
        actual_dram_bytes=actual_bytes,
    )
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = format_floor_markdown(report)
    if args.md_out:
        Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md_out).write_text(md + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(md)
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    ours_sass, ours_ncu = _load_side("ours", args)
    champ_sass, champ_ncu = _load_side("champ", args)

    if not any([ours_sass, ours_ncu, champ_sass, champ_ncu]):
        raise ValueError("Provide at least one SASS or NCU source for --ours-* / --champ-*")

    physical_floor: Optional[Dict[str, Any]] = None
    if args.floor_json:
        physical_floor = json.loads(Path(args.floor_json).read_text(encoding="utf-8"))

    # Resolve hardware profile (prefer explicit flags, else floor_json hardware, else default preset)
    if args.hw_profile or args.auto_gpu or args.hw_preset:
        hw = resolve_hw_profile(
            preset=args.hw_preset,
            profile_path=args.hw_profile,
            auto_gpu=args.auto_gpu,
            lock_file=None if args.no_lock else args.lock_file,
        )
    elif physical_floor and isinstance(physical_floor.get("hardware"), dict):
        hw = dict(physical_floor["hardware"])
    else:
        hw = resolve_hw_profile(preset="rtx5060ti_sm120")

    derived: Dict[str, Any] = {}
    o_dur = ours_ncu.get("duration_us") if ours_ncu else None
    c_dur = champ_ncu.get("duration_us") if champ_ncu else None
    if o_dur and c_dur and c_dur > 0:
        derived["latency_ratio_ours_over_champ"] = round(o_dur / c_dur, 4)
        derived["speedup_gap_pct"] = round((o_dur / c_dur - 1.0) * 100.0, 2)

    flops_val = args.flops
    bytes_val = args.bytes
    if physical_floor:
        wl = physical_floor.get("workload") or {}
        if not flops_val and wl.get("flops"):
            flops_val = float(wl["flops"])
        if not bytes_val and wl.get("logical_bytes"):
            bytes_val = float(wl["logical_bytes"])
        t_fl = (physical_floor.get("roofline") or {}).get("t_floor_us")
        if t_fl and t_fl > 0:
            if o_dur and o_dur > 0:
                derived["ours_vs_floor_ratio"] = round(o_dur / t_fl, 4)
                derived["ours_sol_efficiency_pct"] = round((t_fl / o_dur) * 100.0, 2)
            if c_dur and c_dur > 0:
                derived["champ_vs_floor_ratio"] = round(c_dur / t_fl, 4)
                derived["champ_sol_efficiency_pct"] = round((t_fl / c_dur) * 100.0, 2)
        if bytes_val and bytes_val > 0:
            if ours_ncu and ours_ncu.get("dram_bytes") is not None:
                derived["ours_bytes_amplification"] = round(ours_ncu["dram_bytes"] / bytes_val, 4)
            if champ_ncu and champ_ncu.get("dram_bytes") is not None:
                derived["champ_bytes_amplification"] = round(champ_ncu["dram_bytes"] / bytes_val, 4)

    if flops_val and flops_val > 0:
        if o_dur and o_dur > 0:
            derived["ours_tflops"] = round((flops_val * 1e-12) / (o_dur * 1e-6), 2)
        if c_dur and c_dur > 0:
            derived["champ_tflops"] = round((flops_val * 1e-12) / (c_dur * 1e-6), 2)
    if bytes_val and bytes_val > 0:
        if o_dur and o_dur > 0:
            derived["ours_algo_gbs"] = round((bytes_val * 1e-9) / (o_dur * 1e-6), 2)
        if c_dur and c_dur > 0:
            derived["champ_algo_gbs"] = round((bytes_val * 1e-9) / (c_dur * 1e-6), 2)

    fp_diff: Optional[Dict[str, Any]] = None
    if ours_sass and champ_sass:
        fp_diff = compare_sass_fingerprints(
            ours_sass.get("sass_fingerprint") or {},
            champ_sass.get("sass_fingerprint") or {},
        )

    gaps = diagnose_coordinate_gaps(
        ours_sass=ours_sass,
        champ_sass=champ_sass,
        ours_ncu=ours_ncu,
        champ_ncu=champ_ncu,
        ours_name=args.ours_name,
        champ_name=args.champ_name,
        hw=hw,
    )

    report: Dict[str, Any] = {
        "timestamp": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": hw,
        "ours_name": args.ours_name,
        "champ_name": args.champ_name,
        "physical_floor": physical_floor,
        "derived": derived,
        "sass_fingerprint_diff": fp_diff,
        "ours": {"sass": ours_sass, "ncu": ours_ncu},
        "champion": {"sass": champ_sass, "ncu": champ_ncu},
        "actionable_gaps": gaps,
    }

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = format_diff_markdown(report)
    if args.md_out:
        Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md_out).write_text(md + "\n", encoding="utf-8")

    print(md)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="whitebox_diff.py",
        description="Universal Hardware-Agnostic White-Box SASS + NCU + Roofline Floor Harness",
    )
    sub = p.add_subparsers(dest="subcmd", required=True)

    # floor
    sp_f = sub.add_parser("floor", help="Compute hardware-agnostic physical speed-of-light roofline floor")
    sp_f.add_argument("--hw-preset", default=None, choices=sorted(HARDWARE_PRESETS.keys()), help="Built-in GPU preset")
    sp_f.add_argument("--hw-profile", default=None, help="Path to custom hardware profile JSON")
    sp_f.add_argument("--auto-gpu", action="store_true", help="Probe live GPU via nvidia-smi + libcudart")
    sp_f.add_argument("--device-name", default=None, help="Override GPU device name")
    sp_f.add_argument("--arch", default=None, help="Override GPU arch (e.g. sm_120, sm_90, sm_100)")
    sp_f.add_argument("--sm-count", type=int, default=None, help="Override SM count")
    sp_f.add_argument("--l2-mib", type=float, default=None, help="Override L2 cache size (MiB)")
    sp_f.add_argument("--dram-bw-gbs", type=float, default=None, help="Override theoretical DRAM BW (GB/s)")
    sp_f.add_argument("--dram-bw-eff-gbs", type=float, default=None, help="Override measured/effective DRAM BW (GB/s)")
    sp_f.add_argument("--peak-fp32-tf", type=float, default=None, help="Override peak FP32 TFLOPS")
    sp_f.add_argument("--peak-bf16-tf", type=float, default=None, help="Override peak BF16 TFLOPS")
    sp_f.add_argument("--peak-fp16-tf", type=float, default=None, help="Override peak FP16 TFLOPS")
    sp_f.add_argument("--peak-fp8-tf", type=float, default=None, help="Override peak FP8 TFLOPS")
    sp_f.add_argument("--peak-fp4-tf", type=float, default=None, help="Override peak FP4 TFLOPS")
    sp_f.add_argument("--bytes", type=float, default=None, help="Logical minimum memory bytes")
    sp_f.add_argument("--flops", type=float, default=None, help="Total algorithmic FLOPs")
    sp_f.add_argument("--dtype", default="bf16", choices=["fp32", "tf32", "bf16", "fp16", "fp8", "mxfp8", "fp4", "nvfp4"], help="Compute/input dtype")
    sp_f.add_argument("--out-dtype", default="bf16", choices=["fp32", "bf16", "fp16", "fp8"], help="Output dtype for --op gemm")
    sp_f.add_argument("--op", default=None, choices=["gemm", "attention"], help="Optional op shorthand")
    sp_f.add_argument("--m", type=int, default=None, help="GEMM M")
    sp_f.add_argument("--n", type=int, default=None, help="GEMM N")
    sp_f.add_argument("--k", type=int, default=None, help="GEMM K")
    sp_f.add_argument("--b", type=int, default=1, help="Attention batch size B")
    sp_f.add_argument("--hq", type=int, default=None, help="Attention query heads Hq")
    sp_f.add_argument("--hkv", type=int, default=None, help="Attention KV heads Hkv")
    sp_f.add_argument("--q-len", type=int, default=None, help="Attention query sequence length")
    sp_f.add_argument("--kv-len", type=int, default=None, help="Attention KV sequence length")
    sp_f.add_argument("--d", type=int, default=None, help="Attention head dim D")
    sp_f.add_argument("--causal", action="store_true", help="Causal mask (0.5x FLOPs) for --op attention")
    sp_f.add_argument("--actual-us", type=float, default=None, help="Measured kernel latency (us) for headroom calc")
    sp_f.add_argument("--actual-bytes", type=float, default=None, help="Measured DRAM bytes for amplification calc")
    sp_f.add_argument("--ncu-json", default=None, help="Load actual duration/bytes from `whitebox_diff.py ncu/diff` JSON")
    sp_f.add_argument("--ncu-csv", default=None, help="Load actual duration/bytes from `ncu --csv`")
    sp_f.add_argument("--ncu-filter", default=None, help="Kernel name regex filter for --ncu-csv")
    sp_f.add_argument("--ncu-idx", type=int, default=-1, help="Record index for --ncu-json/--ncu-csv")
    sp_f.add_argument("--lock-file", default=DEFAULT_LOCK_FILE, help="flock path when using --auto-gpu")
    sp_f.add_argument("--no-lock", action="store_true", help="Disable flock wrapping")
    sp_f.add_argument("--json", action="store_true", help="Print JSON to stdout")
    sp_f.add_argument("--json-out", default=None, help="Write JSON floor report to file")
    sp_f.add_argument("--md-out", default=None, help="Write Markdown floor report to file")
    sp_f.set_defaults(func=_cmd_floor)

    # list-symbols
    sp_ls = sub.add_parser("list-symbols", help="List CUDA kernel symbols and ELF resource usage")
    sp_ls.add_argument("binary", help="Path to ELF executable, .o, .a, .so, or .cubin")
    sp_ls.add_argument("--filter", default=None, help="Case-insensitive regex filter on symbol name")
    sp_ls.add_argument("--json", action="store_true", help="Output JSON")
    sp_ls.set_defaults(func=_cmd_list_symbols)

    # sass
    sp_s = sub.add_parser("sass", help="Parse SASS instruction mix, ratios & sass_fingerprint for a single kernel")
    sp_s.add_argument("--bin", dest="binary", default=None, help="Path to ELF/.o/.a/.so/.cubin")
    sp_s.add_argument("--sass-file", default=None, help="Path to pre-dumped cuobjdump/nvdisasm/ncu SASS text")
    sp_s.add_argument("--symbol", default=None, help="Exact name, substring, or regex for kernel symbol")
    sp_s.add_argument("--name", default=None, help="Display title for Markdown")
    sp_s.add_argument("--nvdisasm", action="store_true", help="Use nvdisasm instead of cuobjdump")
    sp_s.add_argument("--json", action="store_true", help="Print JSON to stdout")
    sp_s.add_argument("--json-out", default=None, help="Write JSON report to file")
    sp_s.add_argument("--md-out", default=None, help="Write Markdown summary to file")
    sp_s.set_defaults(func=_cmd_sass)

    # ncu
    sp_n = sub.add_parser("ncu", help="Run ncu --csv under flock (or parse existing CSV)")
    sp_n.add_argument("--cmd", default=None, help="Command line to profile under ncu")
    sp_n.add_argument("--csv-in", default=None, help="Existing ncu --csv output file to parse")
    sp_n.add_argument("--csv-out", default=None, help="Save raw ncu --csv stdout to file")
    sp_n.add_argument("--kernel-regex", default=None, help="NCU --kernel-name regex:<pattern>")
    sp_n.add_argument("--launch-skip", type=int, default=0, help="NCU --launch-skip")
    sp_n.add_argument("--launch-count", type=int, default=1, help="NCU --launch-count")
    sp_n.add_argument("--cache-control", default="all", choices=["all", "none"], help="NCU --cache-control")
    sp_n.add_argument("--lock-file", default=DEFAULT_LOCK_FILE, help="flock path (default: /tmp/gpu_5060ti.lock)")
    sp_n.add_argument("--no-lock", action="store_true", help="Disable flock wrapping")
    sp_n.add_argument("--filter", default=None, help="Post-parse regex filter on Kernel Name")
    sp_n.add_argument("--json", action="store_true", help="Print JSON to stdout")
    sp_n.add_argument("--json-out", default=None, help="Write JSON records to file")
    sp_n.set_defaults(func=_cmd_ncu)

    # diff
    sp_d = sub.add_parser("diff", help="Diff target/ours kernel vs champion/reference across SASS + NCU (+ floor)")
    for prefix, default_name in [("ours", "Ours"), ("champ", "Champion")]:
        sp_d.add_argument(f"--{prefix}-name", default=default_name, help=f"Label for {prefix} kernel")
        sp_d.add_argument(f"--{prefix}-bin", default=None, help=f"Binary/cubin/obj/so for {prefix} SASS")
        sp_d.add_argument(f"--{prefix}-sass", default=None, help=f"Pre-dumped SASS text file for {prefix}")
        sp_d.add_argument(f"--{prefix}-symbol", default=None, help=f"Kernel symbol/regex for {prefix} SASS")
        sp_d.add_argument(f"--{prefix}-nvdisasm", action="store_true", help=f"Use nvdisasm for {prefix}")
        sp_d.add_argument(f"--{prefix}-ncu-csv", default=None, help=f"Pre-captured ncu --csv file for {prefix}")
        sp_d.add_argument(f"--{prefix}-ncu-cmd", default=None, help=f"Command to profile live with ncu for {prefix}")
        sp_d.add_argument(f"--{prefix}-ncu-kernel", default=None, help=f"NCU --kernel-name regex for {prefix}")
        sp_d.add_argument(f"--{prefix}-ncu-skip", type=int, default=0, help=f"NCU --launch-skip for {prefix}")
        sp_d.add_argument(f"--{prefix}-ncu-count", type=int, default=1, help=f"NCU --launch-count for {prefix}")
        sp_d.add_argument(f"--{prefix}-ncu-csv-out", default=None, help=f"Save raw NCU CSV for {prefix}")
        sp_d.add_argument(f"--{prefix}-ncu-filter", default=None, help=f"Filter regex inside NCU CSV for {prefix}")
        sp_d.add_argument(f"--{prefix}-ncu-idx", type=int, default=-1, help=f"Record index in NCU CSV (default -1)")

    sp_d.add_argument("--hw-preset", default=None, choices=sorted(HARDWARE_PRESETS.keys()), help="Built-in GPU preset")
    sp_d.add_argument("--hw-profile", default=None, help="Path to custom hardware profile JSON")
    sp_d.add_argument("--auto-gpu", action="store_true", help="Probe live GPU via nvidia-smi + libcudart")
    sp_d.add_argument("--floor-json", default=None, help="Physical floor JSON from `whitebox_diff.py floor --json-out`")
    sp_d.add_argument("--flops", type=float, default=None, help="Total algorithmic FLOPs (e.g. 2*M*N*K) for TFLOPS calc")
    sp_d.add_argument("--bytes", type=float, default=None, help="Minimum algorithmic memory bytes for effective GB/s calc")
    sp_d.add_argument("--cache-control", default="all", choices=["all", "none"], help="NCU --cache-control")
    sp_d.add_argument("--lock-file", default=DEFAULT_LOCK_FILE, help="flock path (default: /tmp/gpu_5060ti.lock)")
    sp_d.add_argument("--no-lock", action="store_true", help="Disable flock wrapping")
    sp_d.add_argument("--json-out", default=None, help="Output JSON coordinate-gap summary path")
    sp_d.add_argument("--md-out", default=None, help="Output Markdown diff table path")
    sp_d.set_defaults(func=_cmd_diff)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
