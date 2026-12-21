#!/usr/bin/env python3
"""
exp_ledger.py — Append-Only Contrastive Experiment, Pareto Frontier & Novelty Ledger

Zero-external-dependency Python 3.10+ CLI that turns GPU kernel optimization history into
structured, high-signal context for AI dynamic re-evaluation:
  - `record`:     Append one verified or failed attempt to `ledger.jsonl` (and optional `results.tsv`)
  - `contrast`:   Emit CUDA-L1 / KernelAgent / GEPA contrastive view (champion, Pareto elites,
                  structurally distinct runner-up, recent failures + AI reflexion ASI, and
                  AdaEvolve-style stagnation/anchoring advisory)
  - `pareto`:     Compute true multi-shape non-dominated Pareto frontier (never collapses
                  conflicting shapes like Decode vs Prefill into one scalar average)
  - `novelty`:    Compare a candidate's `sass_fingerprint` against recent entries to distinguish
                  genuine paradigm shifts from cosmetic tile/unroll micro-tweaks
  - `scratchpad`: Append or view distilled hardware truths (`meta_scratchpad.md`)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_head_short() -> Optional[str]:
    if not shutil.which("git"):
        return None
    try:
        p = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
        return p.stdout.strip() if p.returncode == 0 and p.stdout.strip() else None
    except OSError:
        return None


def _load_ledger(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    entries: List[Dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            entries.append(json.loads(s))
        except json.JSONDecodeError:
            continue
    return entries


def _write_tsv(entries: Sequence[Dict[str, Any]], tsv_path: Path) -> None:
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "idx",
        "timestamp",
        "op",
        "variant",
        "branch",
        "status",
        "primary_shape",
        "primary_us",
        "pct_floor",
        "sass_signature",
        "hypothesis",
    ]
    lines = ["\t".join(header)]
    for idx, e in enumerate(entries):
        shapes = e.get("shapes") or {}
        pshape = ""
        pus = ""
        pfloor = ""
        if shapes:
            pshape = next(iter(shapes.keys()))
            sval = shapes[pshape]
            if isinstance(sval, dict):
                pus = str(sval.get("latency_us", ""))
                pfloor = str(sval.get("pct_floor", ""))
            else:
                pus = str(sval)
        fp = e.get("sass_fingerprint") or {}
        sig = str(fp.get("signature", ""))
        hyp = str(e.get("hypothesis", "")).replace("\t", " ").replace("\n", " ")[:120]
        row = [
            str(idx),
            str(e.get("timestamp", "")),
            str(e.get("op", "")),
            str(e.get("variant", "")),
            str(e.get("branch", "")),
            str(e.get("status", "")),
            pshape,
            pus,
            pfloor,
            sig,
            hyp,
        ]
        lines.append("\t".join(row))
    tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# SASS Fingerprint Extraction & Structural Distance
# ---------------------------------------------------------------------------
_DEFAULT_BUCKET_KEYS = [
    "mma",
    "fma",
    "tma",
    "ldg",
    "ldgsts",
    "ldsm",
    "lds",
    "stg",
    "sts",
    "shfl",
    "bar_sync",
    "conv_pack",
    "int_addr",
]


def extract_sass_fingerprint(obj: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Extract normalized sass_fingerprint from whitebox_diff.py sass/diff JSON or raw fingerprint."""
    if not obj:
        return None
    if "ours" in obj and isinstance(obj["ours"], dict) and obj["ours"].get("sass"):
        sass_obj = obj["ours"]["sass"]
    else:
        sass_obj = obj

    # Native sass_fingerprint emitted by upgraded whitebox_diff.py
    if isinstance(sass_obj.get("sass_fingerprint"), dict):
        fp = dict(sass_obj["sass_fingerprint"])
        # Ensure signature and vector keys are normalized
        if "signature" not in fp:
            parts = [
                str(fp.get("compute_class", fp.get("compute_pipe", "UNKNOWN"))),
                str(fp.get("copy_class", "UNKNOWN")),
                str(fp.get("sync_class", fp.get("sync_schedule", "UNKNOWN"))),
            ]
            fp["signature"] = "|".join(parts)
        return fp

    # Direct fingerprint object passed directly
    if "signature" in sass_obj and any(k in sass_obj for k in ("bucket_vector", "opcode_vector", "vector")):
        return dict(sass_obj)

    # Fallback derivation from whitebox_diff.py `analyze_sass` schema
    counts = sass_obj.get("counts")
    if not isinstance(counts, dict):
        return None
    total = max(int(sass_obj.get("total_insts", 0) or 0), 1)
    mma_vars = sass_obj.get("mma_variants") or {}
    top_mma = next(iter(mma_vars.keys()), "") if isinstance(mma_vars, dict) else ""
    if top_mma.startswith("OMMA"):
        compute_class = "OMMA.SF" if "SF" in top_mma else "OMMA"
    elif top_mma.startswith("QMMA.SF"):
        compute_class = "QMMA.SF"
    elif top_mma.startswith("QGMMA") or top_mma.startswith("GMMA"):
        compute_class = "WGMMA"
    elif top_mma.startswith("UTCMMA"):
        compute_class = "TCGEN05"
    elif top_mma.startswith("QMMA"):
        compute_class = "QMMA"
    elif top_mma.startswith("HMMA"):
        compute_class = "HMMA"
    elif (counts.get("fma") or 0) > 0:
        compute_class = "FMA"
    else:
        compute_class = "SCALAR"

    if (counts.get("tma") or 0) > 0:
        copy_class = "TMA"
    elif (counts.get("ldgsts") or 0) > 0:
        copy_class = "LDGSTS"
    elif (counts.get("ldg_128") or 0) > 0:
        copy_class = "LDG128"
    elif (counts.get("ldg") or 0) > 0:
        copy_class = "LDG"
    else:
        copy_class = "NONE"

    sync_tags: List[str] = []
    if (counts.get("bar_sync") or 0) > 0:
        sync_tags.append("BAR")
    if (counts.get("shfl") or 0) > 0:
        sync_tags.append("SHFL")
    if (counts.get("ldsm") or 0) > 0:
        sync_tags.append("LDSM")
    sync_class = "+".join(sync_tags) if sync_tags else "NOSYNC"

    vec = {k: round((counts.get(k, 0) or 0) / total, 5) for k in _DEFAULT_BUCKET_KEYS}
    return {
        "compute_class": compute_class,
        "copy_class": copy_class,
        "sync_class": sync_class,
        "signature": f"{compute_class}|{copy_class}|{sync_class}",
        "opcode_vector": vec,
    }


def _vector_cosine_distance(v1: Dict[str, float], v2: Dict[str, float]) -> float:
    keys = set(v1.keys()) | set(v2.keys())
    if not keys:
        return 0.0
    dot = sum(float(v1.get(k, 0.0)) * float(v2.get(k, 0.0)) for k in keys)
    n1 = math.sqrt(sum(float(v1.get(k, 0.0)) ** 2 for k in keys))
    n2 = math.sqrt(sum(float(v2.get(k, 0.0)) ** 2 for k in keys))
    if n1 == 0.0 or n2 == 0.0:
        return 1.0 if n1 != n2 else 0.0
    cos = max(-1.0, min(1.0, dot / (n1 * n2)))
    return round(1.0 - cos, 5)


def evaluate_novelty(
    cand_fp: Dict[str, Any],
    history: Sequence[Dict[str, Any]],
    window: int = 5,
) -> Dict[str, Any]:
    recent = [e for e in history if e.get("sass_fingerprint")][-window:]
    cand_sig = str(cand_fp.get("signature", ""))
    cand_vec = cand_fp.get("bucket_vector") or cand_fp.get("opcode_vector") or cand_fp.get("vector") or {}

    if not recent:
        return {
            "classification": "PARADIGM_SHIFT",
            "reason": "First recorded SASS fingerprint for this operator",
            "candidate_signature": cand_sig,
            "nearest_variant": None,
            "min_cosine_distance": 1.0,
            "signature_match_count": 0,
        }

    sig_matches = 0
    best_dist = 1.0
    nearest_var = None
    nearest_sig = None

    for e in recent:
        fp = e["sass_fingerprint"]
        esig = str(fp.get("signature", ""))
        evec = fp.get("bucket_vector") or fp.get("opcode_vector") or fp.get("vector") or {}
        if esig == cand_sig and cand_sig:
            sig_matches += 1
        d = _vector_cosine_distance(cand_vec, evec) if (cand_vec and evec) else (0.0 if esig == cand_sig else 1.0)
        if d < best_dist:
            best_dist = d
            nearest_var = e.get("variant")
            nearest_sig = esig

    # Compare macro pipe/copy class (first 2 fields of signature)
    cand_macro = "|".join(cand_sig.split("|")[:2])
    recent_macros = {"|".join(str(e["sass_fingerprint"].get("signature", "")).split("|")[:2]) for e in recent}

    if cand_macro not in recent_macros or best_dist >= 0.15:
        cls = "PARADIGM_SHIFT"
        reason = f"New macro execution/copy class or high SASS distance (dist={best_dist:.4f} vs nearest '{nearest_var}')"
    elif sig_matches == 0 or best_dist >= 0.04:
        cls = "MODERATE_VARIATION"
        reason = f"Distinct sync/opcode mix within macro paradigm (dist={best_dist:.4f} vs '{nearest_var}')"
    else:
        cls = "COSMETIC_MICRO_TWEAK"
        reason = (
            f"Same SASS signature '{cand_sig}' ({sig_matches}/{len(recent)} recent) "
            f"and tiny opcode-mix distance ({best_dist:.4f} vs '{nearest_var}')"
        )

    return {
        "classification": cls,
        "reason": reason,
        "candidate_signature": cand_sig,
        "nearest_variant": nearest_var,
        "nearest_signature": nearest_sig,
        "min_cosine_distance": round(best_dist, 5),
        "signature_match_count": sig_matches,
        "window_size": len(recent),
    }


# ---------------------------------------------------------------------------
# Multi-Shape Pareto Frontier (GEPA-Style)
# ---------------------------------------------------------------------------
def _shape_latency(entry: Dict[str, Any], shape_key: str) -> Optional[float]:
    shapes = entry.get("shapes") or {}
    val = shapes.get(shape_key)
    if val is None:
        return None
    if isinstance(val, dict):
        v = val.get("latency_us")
        return float(v) if v is not None else None
    return float(val)


def compute_pareto_frontier(entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    passed = [e for e in entries if e.get("status") == "PASS" and (e.get("shapes") or {})]
    all_shapes: List[str] = []
    seen = set()
    for e in passed:
        for k in (e.get("shapes") or {}).keys():
            if k not in seen:
                seen.add(k)
                all_shapes.append(k)

    shape_winners: Dict[str, Dict[str, Any]] = {}
    for sk in all_shapes:
        cands = [(e, _shape_latency(e, sk)) for e in passed]
        cands = [(e, v) for e, v in cands if v is not None]
        if cands:
            best_e, best_v = min(cands, key=lambda x: x[1])
            shape_winners[sk] = {
                "variant": best_e.get("variant"),
                "exp_id": best_e.get("exp_id"),
                "latency_us": best_v,
                "signature": (best_e.get("sass_fingerprint") or {}).get("signature", ""),
            }

    # Non-dominated set over shared shapes: A dominates B iff A <= B on every shape B has (that A also has)
    # and strictly better on at least one, AND A covers all shapes B covers.
    pareto_elites: List[Dict[str, Any]] = []
    for i, cand in enumerate(passed):
        c_shapes = {k: _shape_latency(cand, k) for k in (cand.get("shapes") or {})}
        c_shapes = {k: v for k, v in c_shapes.items() if v is not None}
        if not c_shapes:
            continue
        dominated = False
        for j, other in enumerate(passed):
            if i == j:
                continue
            o_shapes = {k: _shape_latency(other, k) for k in (other.get("shapes") or {})}
            o_shapes = {k: v for k, v in o_shapes.items() if v is not None}
            if not set(c_shapes.keys()).issubset(set(o_shapes.keys())):
                continue
            all_le = all(o_shapes[k] <= c_shapes[k] + 1e-9 for k in c_shapes)
            any_lt = any(o_shapes[k] < c_shapes[k] - 1e-9 for k in c_shapes)
            if all_le and any_lt:
                dominated = True
                break
        if not dominated:
            pareto_elites.append(
                {
                    "variant": cand.get("variant"),
                    "exp_id": cand.get("exp_id"),
                    "branch": cand.get("branch"),
                    "signature": (cand.get("sass_fingerprint") or {}).get("signature", ""),
                    "shapes": c_shapes,
                }
            )

    # Identify complementary Pareto-merge pairs when distinct variants win different shapes
    unique_winners = sorted({w["variant"] for w in shape_winners.values() if w.get("variant")})
    merge_recommended = len(unique_winners) >= 2
    return {
        "total_pass_entries": len(passed),
        "shapes": all_shapes,
        "shape_winners": shape_winners,
        "pareto_elites": pareto_elites,
        "merge_recommended": merge_recommended,
        "complementary_winners": unique_winners,
    }


# ---------------------------------------------------------------------------
# Contrastive Re-Evaluation Context & Stagnation Advisory
# ---------------------------------------------------------------------------
def build_contrast_report(
    entries: Sequence[Dict[str, Any]],
    op: str,
    top_k: int = 3,
    failures: int = 3,
    window: int = 3,
    min_gain_pct: float = 3.0,
    primary_shape: Optional[str] = None,
) -> Dict[str, Any]:
    op_entries = [e for e in entries if e.get("op") == op]
    pareto = compute_pareto_frontier(op_entries)

    passed = [e for e in op_entries if e.get("status") == "PASS"]
    failed = [e for e in op_entries if e.get("status") != "PASS"]

    # Choose primary shape for ranking
    pshape = primary_shape
    if not pshape and pareto["shapes"]:
        pshape = pareto["shapes"][-1]

    ranked_pass: List[Tuple[float, Dict[str, Any]]] = []
    for e in passed:
        v = _shape_latency(e, pshape) if pshape else None
        if v is not None:
            ranked_pass.append((v, e))
    ranked_pass.sort(key=lambda x: x[0])

    champion = ranked_pass[0][1] if ranked_pass else None
    # Prefer structurally distinct runner-up if available
    runner_up = None
    if champion and len(ranked_pass) > 1:
        champ_sig = (champion.get("sass_fingerprint") or {}).get("signature", "")
        for _, cand in ranked_pass[1:]:
            if (cand.get("sass_fingerprint") or {}).get("signature", "") != champ_sig:
                runner_up = cand
                break
        if runner_up is None:
            runner_up = ranked_pass[1][1]

    # Stagnation & anchoring advisory (AdaEvolve-style velocity + SASS signature check)
    recent_all = op_entries[-window:] if window > 0 else []
    recent_pass_vals = [
        _shape_latency(e, pshape) for e in passed[-window:] if pshape and _shape_latency(e, pshape) is not None
    ]
    stagnated = False
    stagnation_reasons: List[str] = []
    gain_over_window_pct: Optional[float] = None

    if len(recent_pass_vals) >= 2 and pshape:
        older_best = min(
            (_shape_latency(e, pshape) for e in passed[:-window] if _shape_latency(e, pshape) is not None),
            default=recent_pass_vals[0],
        )
        recent_best = min(recent_pass_vals)
        if older_best and older_best > 0:
            gain_over_window_pct = round((older_best - recent_best) / older_best * 100.0, 3)
            if len(op_entries) >= window and gain_over_window_pct < min_gain_pct:
                stagnated = True
                stagnation_reasons.append(
                    f"Gain over last {window} attempt(s) on '{pshape}' is {gain_over_window_pct:+.2f}% (< {min_gain_pct:.1f}%)"
                )
    elif len(recent_all) >= window and all(e.get("status") != "PASS" for e in recent_all):
        stagnated = True
        stagnation_reasons.append(f"All last {window} attempt(s) failed hard gates or noise rejection")

    recent_sigs = [
        (e.get("sass_fingerprint") or {}).get("signature", "")
        for e in recent_all
        if (e.get("sass_fingerprint") or {}).get("signature")
    ]
    anchored_on_same_sass = len(recent_sigs) >= window and len(set(recent_sigs)) == 1
    if anchored_on_same_sass:
        stagnated = True
        stagnation_reasons.append(
            f"Last {len(recent_sigs)} attempt(s) share identical SASS signature '{recent_sigs[0]}'"
        )

    def _brief(e: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not e:
            return None
        return {
            "exp_id": e.get("exp_id"),
            "variant": e.get("variant"),
            "branch": e.get("branch"),
            "status": e.get("status"),
            "shapes": e.get("shapes"),
            "sass_signature": (e.get("sass_fingerprint") or {}).get("signature"),
            "hypothesis": e.get("hypothesis"),
            "diagnosis": e.get("diagnosis"),
            "reflexion": e.get("reflexion"),
            "next_pivot": e.get("next_pivot"),
        }

    return {
        "op": op,
        "total_entries": len(op_entries),
        "primary_shape": pshape,
        "champion": _brief(champion),
        "runner_up": _brief(runner_up),
        "top_k_passed": [_brief(e) for _, e in ranked_pass[:top_k]],
        "recent_failures": [_brief(e) for e in failed[-failures:]],
        "pareto": pareto,
        "stagnation": {
            "paradigm_jump_recommended": stagnated,
            "gain_over_window_pct": gain_over_window_pct,
            "anchored_on_same_sass": anchored_on_same_sass,
            "reasons": stagnation_reasons,
        },
    }


def _format_contrast_md(rep: Dict[str, Any]) -> str:
    lines = [
        f"# Contrastive Re-Evaluation Context: `{rep['op']}`",
        f"- Entries: `{rep['total_entries']}` | Primary Shape: `{rep['primary_shape'] or 'n/a'}`",
    ]
    st = rep["stagnation"]
    if st["paradigm_jump_recommended"]:
        lines.append(
            f"- **ADVISORY [PARADIGM_JUMP_RECOMMENDED]**: " + "; ".join(st["reasons"])
        )
    else:
        lines.append("- **Velocity**: Active progress (no stagnation alert)")
    lines.append("")

    for title, item in [("Champion", rep["champion"]), ("Runner-Up (Distinct)", rep["runner_up"])]:
        if not item:
            continue
        lines.append(f"## {title}: `{item['variant']}` (`{item['status']}`)")
        lines.append(f"- SASS Signature: `{item.get('sass_signature') or 'n/a'}` | Shapes: `{item.get('shapes')}`")
        if item.get("hypothesis"):
            lines.append(f"- Hypothesis: {item['hypothesis']}")
        if item.get("diagnosis"):
            lines.append(f"- Diagnosis: {item['diagnosis']}")
        if item.get("reflexion"):
            lines.append(f"- Reflexion (ASI): {item['reflexion']}")
        lines.append("")

    if rep["recent_failures"]:
        lines.append("## Recent Informative Failures / Reverts")
        for f in rep["recent_failures"]:
            lines.append(
                f"- `{f['variant']}` (`{f['status']}`, sig=`{f.get('sass_signature') or 'n/a'}`): "
                f"hyp={f.get('hypothesis') or '-'} | reflexion={f.get('reflexion') or '-'}"
            )
        lines.append("")

    p = rep["pareto"]
    if p["shape_winners"]:
        lines.append("## Multi-Shape Pareto Winners")
        for sk, w in p["shape_winners"].items():
            lines.append(f"- `{sk}` -> **`{w['variant']}`** (`{w['latency_us']} us`, sig=`{w['signature'] or 'n/a'}`)")
        if p["merge_recommended"]:
            lines.append(f"- *Pareto Merge Candidate*: complementary shape winners = `{p['complementary_winners']}`")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Handlers
# ---------------------------------------------------------------------------
def _parse_shape_args(shape_args: Sequence[str], shapes_json: Optional[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if shapes_json:
        out.update(json.loads(Path(shapes_json).read_text(encoding="utf-8")))
    for s in shape_args:
        if "=" not in s:
            raise ValueError(f"Expected --shape KEY=LATENCY_US, got '{s}'")
        k, v = s.split("=", 1)
        out[k.strip()] = {"latency_us": float(v.strip())}
    return out


def _cmd_record(args: argparse.Namespace) -> int:
    ledger_path = Path(args.ledger)
    existing = _load_ledger(ledger_path)

    eval_obj = json.loads(Path(args.eval_json).read_text(encoding="utf-8")) if args.eval_json else None
    ab_obj = json.loads(Path(args.ab_json).read_text(encoding="utf-8")) if args.ab_json else None
    wb_obj = json.loads(Path(args.whitebox_json).read_text(encoding="utf-8")) if args.whitebox_json else None
    sass_obj = json.loads(Path(args.sass_json).read_text(encoding="utf-8")) if args.sass_json else None
    floor_obj = json.loads(Path(args.floor_json).read_text(encoding="utf-8")) if args.floor_json else None

    status = args.status
    if not status:
        if eval_obj is not None and not eval_obj.get("overall_pass", False):
            status = "FAIL_GATE"
        elif ab_obj is not None and not ab_obj.get("pass", False):
            status = "FAIL_NOISE"
        else:
            status = "PASS"

    shapes = _parse_shape_args(args.shape or [], args.shapes_json)
    if floor_obj and shapes:
        # Attach pct_floor to first shape if floor matches (supports whitebox_diff.py floor schema)
        hr = floor_obj.get("headroom") or {}
        obs = floor_obj.get("observed") or {}
        pf = hr.get("sol_efficiency_pct") or obs.get("pct_of_physical_floor") or floor_obj.get("actual_over_floor_ratio")
        first_k = next(iter(shapes.keys()))
        if pf is not None and isinstance(shapes[first_k], dict):
            shapes[first_k]["pct_floor"] = pf

    fp = extract_sass_fingerprint(sass_obj) or extract_sass_fingerprint(wb_obj)
    if fp is None and args.signature:
        fp = {"signature": args.signature, "opcode_vector": {}}

    ncu_summary = None
    if wb_obj and isinstance(wb_obj.get("ours"), dict) and wb_obj["ours"].get("ncu"):
        ncu = wb_obj["ours"]["ncu"]
        ncu_summary = {
            "duration_us": ncu.get("duration_us"),
            "sm_throughput_pct": ncu.get("sm_throughput_pct"),
            "tensor_pipe_cycles_pct": ncu.get("tensor_pipe_cycles_pct"),
            "dram_bw_gbs": ncu.get("dram_bw_gbs"),
            "achieved_occupancy_pct": ncu.get("achieved_occupancy_pct"),
            "top_stalls": (ncu.get("top_stalls") or [])[:3],
        }

    op_history = [e for e in existing if e.get("op") == args.op]
    nov = evaluate_novelty(fp, op_history, window=5) if fp else None

    ts = _utc_now()
    rec = {
        "exp_id": f"{ts}_{args.op}_{args.variant}",
        "timestamp": ts,
        "op": args.op,
        "variant": args.variant,
        "branch": args.branch,
        "parent": args.parent,
        "git_ref": args.git_ref or _git_head_short(),
        "status": status,
        "hard_gates_pass": eval_obj.get("overall_pass") if eval_obj else (status == "PASS"),
        "abba_verdict": ab_obj.get("verdict") if ab_obj else None,
        "shapes": shapes,
        "sass_fingerprint": fp,
        "novelty": nov,
        "ncu_summary": ncu_summary,
        "hypothesis": args.hypothesis or "",
        "diagnosis": args.diagnosis or "",
        "reflexion": args.reflexion or "",
        "next_pivot": args.next_pivot or "",
    }

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")

    if args.tsv:
        _write_tsv(existing + [rec], Path(args.tsv))

    if args.json:
        print(json.dumps(rec, indent=2))
    else:
        nov_str = f" | novelty={nov['classification']} (dist={nov['min_cosine_distance']})" if nov else ""
        print(f"[RECORDED] {rec['exp_id']} | status={status}{nov_str}")
    return 0


def _cmd_contrast(args: argparse.Namespace) -> int:
    entries = _load_ledger(Path(args.ledger))
    rep = build_contrast_report(
        entries=entries,
        op=args.op,
        top_k=args.top_k,
        failures=args.failures,
        window=args.window,
        min_gain_pct=args.min_gain_pct,
        primary_shape=args.primary_shape,
    )
    md = _format_contrast_md(rep)
    if args.md_out:
        Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md_out).write_text(md + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(md)
    return 0


def _cmd_pareto(args: argparse.Namespace) -> int:
    entries = [e for e in _load_ledger(Path(args.ledger)) if e.get("op") == args.op]
    rep = compute_pareto_frontier(entries)
    lines = [
        f"# Multi-Shape Pareto Frontier: `{args.op}`",
        f"- Passed entries: `{rep['total_pass_entries']}` | Non-dominated elites: `{len(rep['pareto_elites'])}`",
        "",
        "| Shape | Winning Variant | Latency (us) | SASS Signature |",
        "|---|---|---:|---|",
    ]
    for sk, w in rep["shape_winners"].items():
        lines.append(f"| `{sk}` | `{w['variant']}` | {w['latency_us']} | `{w['signature'] or 'n/a'}` |")
    if rep["merge_recommended"]:
        lines.append("")
        lines.append(f"- **Pareto Merge Advisory**: Multiple shape winners detected: `{rep['complementary_winners']}`")
    md = "\n".join(lines)
    if args.md_out:
        Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md_out).write_text(md + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(md)
    return 0


def _cmd_novelty(args: argparse.Namespace) -> int:
    entries = [e for e in _load_ledger(Path(args.ledger)) if e.get("op") == args.op]
    cand_fp = None
    if args.sass_json:
        cand_fp = extract_sass_fingerprint(json.loads(Path(args.sass_json).read_text(encoding="utf-8")))
    elif args.whitebox_json:
        cand_fp = extract_sass_fingerprint(json.loads(Path(args.whitebox_json).read_text(encoding="utf-8")))
    elif args.signature:
        cand_fp = {"signature": args.signature, "opcode_vector": {}}
    if not cand_fp:
        raise ValueError("Provide --sass-json, --whitebox-json, or --signature")

    res = evaluate_novelty(cand_fp, entries, window=args.window)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"[{res['classification']}] sig='{res['candidate_signature']}' | "
            f"dist={res['min_cosine_distance']} vs nearest='{res['nearest_variant']}' | {res['reason']}"
        )
    return 0


def _cmd_scratchpad(args: argparse.Namespace) -> int:
    sp = Path(args.path)
    if args.add:
        sp.parent.mkdir(parents=True, exist_ok=True)
        if not sp.is_file():
            sp.write_text("# GPU Kernel Optimization Meta-Scratchpad\n\n", encoding="utf-8")
        tag = f"[{args.op}] " if args.op else ""
        with sp.open("a", encoding="utf-8") as f:
            f.write(f"- `{_utc_now()}` {tag}{args.add.strip()}\n")
        print(f"[ADDED] Appended lesson to {sp}")
    else:
        if not sp.is_file():
            print(f"(empty scratchpad: {sp})")
        else:
            print(sp.read_text(encoding="utf-8"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="exp_ledger.py",
        description="Append-Only Contrastive Experiment, Pareto Frontier & Novelty Ledger",
    )
    sub = p.add_subparsers(dest="subcmd", required=True)

    # record
    sr = sub.add_parser("record", help="Append an experiment record to ledger.jsonl")
    sr.add_argument("--ledger", default="ledger.jsonl", help="Path to append-only ledger.jsonl")
    sr.add_argument("--tsv", default=None, help="Optional results.tsv to keep synced")
    sr.add_argument("--op", required=True, help="Operator name (e.g. gemm_fp8, gdn_prefill)")
    sr.add_argument("--variant", required=True, help="Variant identifier (e.g. v8_tma_warpspec)")
    sr.add_argument("--branch", default="main", help="Branch or island name")
    sr.add_argument("--parent", default=None, help="Parent variant name")
    sr.add_argument("--git-ref", default=None, help="Override git ref")
    sr.add_argument("--status", default=None, choices=["PASS", "FAIL_GATE", "FAIL_NOISE", "REVERTED"])
    sr.add_argument("--eval-json", default=None, help="iron_judge.py verify JSON")
    sr.add_argument("--ab-json", default=None, help="iron_judge.py ab JSON")
    sr.add_argument("--whitebox-json", default=None, help="whitebox_diff.py diff JSON")
    sr.add_argument("--sass-json", default=None, help="whitebox_diff.py sass JSON")
    sr.add_argument("--floor-json", default=None, help="whitebox_diff.py floor JSON")
    sr.add_argument("--signature", default=None, help="Manual SASS signature override if no sass JSON")
    sr.add_argument("--shape", action="append", default=None, help="Shape measurement KEY=LATENCY_US (repeatable)")
    sr.add_argument("--shapes-json", default=None, help="JSON dict of shape measurements")
    sr.add_argument("--hypothesis", default=None)
    sr.add_argument("--diagnosis", default=None)
    sr.add_argument("--reflexion", default=None)
    sr.add_argument("--next-pivot", default=None)
    sr.add_argument("--json", action="store_true")
    sr.set_defaults(func=_cmd_record)

    # contrast
    sc = sub.add_parser("contrast", help="Emit contrastive re-evaluation context & stagnation advisory")
    sc.add_argument("--ledger", default="ledger.jsonl")
    sc.add_argument("--op", required=True)
    sc.add_argument("--top-k", type=int, default=3)
    sc.add_argument("--failures", type=int, default=3)
    sc.add_argument("--window", type=int, default=3)
    sc.add_argument("--min-gain-pct", type=float, default=3.0)
    sc.add_argument("--primary-shape", default=None)
    sc.add_argument("--md-out", default=None)
    sc.add_argument("--json", action="store_true")
    sc.set_defaults(func=_cmd_contrast)

    # pareto
    sp = sub.add_parser("pareto", help="Compute multi-shape non-dominated Pareto frontier")
    sp.add_argument("--ledger", default="ledger.jsonl")
    sp.add_argument("--op", required=True)
    sp.add_argument("--md-out", default=None)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=_cmd_pareto)

    # novelty
    sn = sub.add_parser("novelty", help="Check candidate SASS structural novelty vs recent entries")
    sn.add_argument("--ledger", default="ledger.jsonl")
    sn.add_argument("--op", required=True)
    sn.add_argument("--sass-json", default=None)
    sn.add_argument("--whitebox-json", default=None)
    sn.add_argument("--signature", default=None)
    sn.add_argument("--window", type=int, default=5)
    sn.add_argument("--json", action="store_true")
    sn.set_defaults(func=_cmd_novelty)

    # scratchpad
    ss = sub.add_parser("scratchpad", help="Append or print distilled hardware lessons")
    ss.add_argument("--path", default="meta_scratchpad.md")
    ss.add_argument("--op", default=None)
    ss.add_argument("--add", default=None, help="Distilled lesson text to append")
    ss.set_defaults(func=_cmd_scratchpad)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
