#!/usr/bin/env python3
"""
gen_e8p_codebook.py — Clean-Room MIT Generator for the .q4sm120 v2 E8P_G64 Codebook

Generates the exact 2,048-byte (256 x 8 uint8) positive-octant 8-D vector
quantization codebook used by `kernels/q4sm120_e8p_v2.cuh` and
`scripts/pack_q4sm120_v2_proto.py` from pure mathematics and deterministic
CPU NumPy (zero third-party/GPL code, zero GPU atomic nondeterminism).

Derivation (100% clean-room, MIT-licensed):
  1. Enumerate the 256 shortest odd-integer lattice vectors in {1, 3, 5, 7}^8
     with squared Euclidean norm <= 48, sorted lexicographically by (||v||_2^2, v).
     This provides a symmetric positive-octant lattice initialization inspired
     by shifted E8 shells and QuIP#'s "index + 8 sign bits" decomposition.
  2. Draw 400,000 i.i.d. 8-D folded standard Gaussian vectors |N(0, I_8)| using
     NumPy's PCG64 generator (`np.random.default_rng(120)`), matching the
     approximately isotropic Gaussian distribution induced by WHT-64 rotation.
  3. Run 60 deterministic float64 Lloyd-Max (k-means) refinement iterations using
     exact `np.bincount` coordinate accumulation (zero atomic-add race).
  4. Scale linearly so max(C) = 127 and round to uint8 in [1, 127]. Because
     every magnitude is strictly non-zero (>= 1), two's-complement byte-wise
     negation inside packed uint32 words never carries across byte boundaries,
     enabling a 3-ALU carry-free sign flip for sm_120a `__dp4a`.

Usage:
  python3 scripts/gen_e8p_codebook.py --verify
  python3 scripts/gen_e8p_codebook.py --emit-cpp
  python3 scripts/gen_e8p_codebook.py --emit-b64
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import itertools
import re
import sys
import zlib
from pathlib import Path
from typing import Tuple

import numpy as np

# Fixed clean-room derivation parameters (do not change without updating C++/Python tables)
SEED = 120
NUM_SAMPLES = 400_000
NUM_ITERS = 60
BATCH_SIZE = 40_000
NUM_CLUSTERS = 256
VEC_DIM = 8


def generate_codebook() -> Tuple[np.ndarray, bytes, str]:
    """Deterministically derive the 256 x 8 uint8 positive-octant codebook on CPU."""
    odd_all = []
    for v in itertools.product((1, 3, 5, 7), repeat=VEC_DIM):
        n2 = sum(x * x for x in v)
        if n2 <= 48:
            odd_all.append((n2, v))
    odd_all.sort()
    c_init = np.array([v for _, v in odd_all[:NUM_CLUSTERS]], dtype=np.float64)

    rng = np.random.default_rng(SEED)
    g_train = np.abs(rng.standard_normal((NUM_SAMPLES, VEC_DIM), dtype=np.float64))

    mean_g_norm = float(np.linalg.norm(g_train, axis=1).mean())
    mean_c_norm = float(np.linalg.norm(c_init, axis=1).mean())
    centroids = c_init * (mean_g_norm / mean_c_norm)

    for _ in range(NUM_ITERS):
        c2 = np.sum(centroids * centroids, axis=1)  # [256]
        sums = np.zeros((NUM_CLUSTERS, VEC_DIM), dtype=np.float64)
        cnts = np.zeros((NUM_CLUSTERS,), dtype=np.int64)
        for i0 in range(0, NUM_SAMPLES, BATCH_SIZE):
            x = g_train[i0 : i0 + BATCH_SIZE]  # [B, 8]
            # Exact squared distance argmin: ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c
            dist = c2[None, :] - 2.0 * (x @ centroids.T)
            idx = np.argmin(dist, axis=1)
            cnts += np.bincount(idx, minlength=NUM_CLUSTERS)
            for d in range(VEC_DIM):
                sums[:, d] += np.bincount(idx, weights=x[:, d], minlength=NUM_CLUSTERS)
        alive = cnts > 0
        centroids[alive] = sums[alive] / cnts[alive, None]

    scale_c = 127.0 / float(centroids.max())
    cb_u8 = np.clip(np.rint(centroids * scale_c), 1, 127).astype(np.uint8)
    raw = cb_u8.tobytes()
    assert len(raw) == NUM_CLUSTERS * VEC_DIM == 2048
    assert int(cb_u8.min()) >= 1 and int(cb_u8.max()) == 127
    sha = hashlib.sha256(raw).hexdigest()
    return cb_u8, raw, sha


def format_cpp_table(raw: bytes) -> str:
    """Format 2,048 bytes as C++ `static constexpr uint2 kE8pV2CodebookHost[256]` rows."""
    u32 = np.frombuffer(raw, dtype="<u4").reshape(NUM_CLUSTERS, 2)
    lines = []
    for i in range(0, NUM_CLUSTERS, 4):
        row = ", ".join(f"{{0x{int(u32[j, 0]):08x}u, 0x{int(u32[j, 1]):08x}u}}" for j in range(i, i + 4))
        lines.append(f"    {row},")
    return "\n".join(lines)


def format_python_b64(raw: bytes, width: int = 88) -> str:
    """Format zlib(level=9)+base64 string wrapped for Python source."""
    b64 = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    chunks = [b64[i : i + width] for i in range(0, len(b64), width)]
    return "\n".join(f'    "{c}"' for c in chunks)


def verify_repo_tables(raw: bytes, sha: str, repo_root: Path) -> bool:
    """Check that both C++ header and Python packer embed the exact generated 2,048 bytes."""
    ok = True

    for rel_path, sym in (
        ("kernels/q4sm120_e8p_v2.cuh", "kE8pV2CodebookHost"),
        ("kernels/q4sm120_e8p_v2.cu", "kE8pV2CodebookDev"),
    ):
        cpp_path = repo_root / rel_path
        cpp_txt = cpp_path.read_text(encoding="utf-8")
        m_block = re.search(rf"{sym}\[256\]\s*=\s*\{{(.*?)\}};", cpp_txt, re.S)
        if not m_block:
            print(f"FAIL: could not parse {sym}[256] in {cpp_path}", file=sys.stderr)
            return False
        vals = [int(h, 16) for h in re.findall(r"0x([0-9a-fA-F]{8})u", m_block.group(1))]
        if len(vals) != 512:
            print(f"FAIL: expected 512 uint32 words in {cpp_path}, found {len(vals)}", file=sys.stderr)
            return False
        cpp_raw = np.array(vals, dtype="<u4").tobytes()
        cpp_sha = hashlib.sha256(cpp_raw).hexdigest()
        if cpp_raw != raw:
            print(f"FAIL: {cpp_path} SHA-256={cpp_sha} != generated {sha}", file=sys.stderr)
            ok = False
        else:
            print(f"PASS: {rel_path} ({sym}) matches 2,048 bytes exactly (SHA-256 {sha})")

    py_path = repo_root / "scripts" / "pack_q4sm120_v2_proto.py"
    py_txt = py_path.read_text(encoding="utf-8")
    m_b64 = re.search(r"_E8P_V2_CB_B64\s*=\s*\((.*?)\)", py_txt, re.S)
    if not m_b64:
        print(f"FAIL: could not parse _E8P_V2_CB_B64 in {py_path}", file=sys.stderr)
        return False
    b64_joined = "".join(re.findall(r'"([^"]+)"', m_b64.group(1)))
    py_raw = zlib.decompress(base64.b64decode(b64_joined))
    py_sha = hashlib.sha256(py_raw).hexdigest()
    if py_raw != raw:
        print(f"FAIL: {py_path} SHA-256={py_sha} != generated {sha}", file=sys.stderr)
        ok = False
    else:
        print(f"PASS: {py_path.relative_to(repo_root)} matches 2,048 bytes exactly (SHA-256 {sha})")

    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean-room MIT generator for .q4sm120 v2 E8P_G64 codebook")
    ap.add_argument("--verify", action="store_true", help="Verify C++ header and Python packer match exact bytes")
    ap.add_argument("--emit-cpp", action="store_true", help="Print C++ uint2[256] initializer rows")
    ap.add_argument("--emit-b64", action="store_true", help="Print zlib+base64 Python string literal")
    ap.add_argument("--out-bin", type=str, default="", help="Optional path to write raw 2,048-byte binary")
    args = ap.parse_args()

    cb_u8, raw, sha = generate_codebook()
    cb_rms = float(np.sqrt(np.mean((cb_u8.astype(np.float64) / 127.0) ** 2)))
    print(f"E8P_G64 Clean-Room Codebook: bytes={len(raw)} min={int(cb_u8.min())} max={int(cb_u8.max())} rms={cb_rms:.6f}")
    print(f"SHA-256: {sha}")

    if args.out_bin:
        Path(args.out_bin).write_bytes(raw)
        print(f"Wrote {args.out_bin}")
    if args.emit_cpp:
        print("\n// --- C++ kE8pV2CodebookHost[256] ---")
        print(format_cpp_table(raw))
    if args.emit_b64:
        print("\n# --- Python _E8P_V2_CB_B64 ---")
        print(format_python_b64(raw))
    if args.verify:
        repo_root = Path(__file__).resolve().parents[1]
        if not verify_repo_tables(raw, sha, repo_root):
            sys.exit(1)


if __name__ == "__main__":
    main()
