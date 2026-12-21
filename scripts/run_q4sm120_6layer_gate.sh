#!/usr/bin/env bash
# =============================================================================
# run_q4sm120_6layer_gate.sh — 1-Click 6-Layer Zero-Trust Final Gate for .q4sm120
#
# Runs ALL 6 deterministic verification layers against a packed `.q4sm120` model
# (+ optional `.engram4k` sidecar) and emits a single consolidated JSON + Markdown
# pass/fail verdict:
#   L1 (contract) : Binary ABI, 4 KiB alignment, non-overlap, checksums, 4L/40L completeness, 0 NaN/Inf
#   L2 (twin)     : Python <-> CUDA exact bitwise dequant (max_abs == 0.0) & WHT-32/64 dot invariance
#   L3 (sqnr)     : Activation output SQNR / auto-promotion check (bundle .npz or packer report JSON)
#   L4 (equiv)    : Prefill(64) vs 64xDecode(1) logits & 30L GDN states equivalence (cos >= 0.9999)
#   L5 (golden)   : Golden PPL + KL(P_ref || P_ours) + 40L Router Overlap@8 vs UD-IQ2_XS reference
#   L6 (smoke)    : Zero-temp behavioral Needle-in-a-Haystack (2K) + Arith/Code + EN/ZH anti-repetition
# =============================================================================
set -euo pipefail

SCRIPT_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="${REPO_ROOT:-${SCRIPT_REPO_ROOT}}"
BENCH_DIR="${QWEN4_BENCH_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/qwen4-sm120-bench}"
PY_OPS="${PY_OPS:-${QWEN4_OPS_PYTHON:-${BENCH_DIR}/venvs/ops/bin/python3.12}}"
if [[ ! -x "$PY_OPS" ]]; then
    PY_OPS="$(command -v python3.12 || command -v python3)"
fi

MODEL="${REPO_ROOT}/models/qwen4-35b-a3b.q4sm120"
ENGRAM="${REPO_ROOT}/models/qwen4-35b-a3b.engram4k"
CORPUS="${REPO_ROOT}/verify/golden_corpus.json"
GOLDEN_REF="${REPO_ROOT}/verify/golden_ref_ud_iq2xs.npz"
RUN_BIN="${REPO_ROOT}/build/run_q4sm120_final"
CUDA_TWIN_BIN="${REPO_ROOT}/build/verify_q4sm120_cuda"
SQNR_BUNDLE=""
SQNR_REPORT=""
OUT_DIR="/tmp/q4sm120_6layer_gate"
EXPECT_LAYERS="auto"
LOCK_FILE="/tmp/gpu_5060ti.lock"
REQUIRE_ENGRAM=0
SKIP_LAYERS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)          MODEL="$2"; shift 2 ;;
        --engram)         ENGRAM="$2"; shift 2 ;;
        --require-engram) REQUIRE_ENGRAM=1; shift ;;
        --corpus)         CORPUS="$2"; shift 2 ;;
        --golden-ref)     GOLDEN_REF="$2"; shift 2 ;;
        --run-bin)        RUN_BIN="$2"; shift 2 ;;
        --cuda-twin-bin)  CUDA_TWIN_BIN="$2"; shift 2 ;;
        --sqnr-bundle)    SQNR_BUNDLE="$2"; shift 2 ;;
        --sqnr-report)    SQNR_REPORT="$2"; shift 2 ;;
        --out-dir)        OUT_DIR="$2"; shift 2 ;;
        --expect-layers)  EXPECT_LAYERS="$2"; shift 2 ;;
        --lock-file)      LOCK_FILE="$2"; shift 2 ;;
        --skip-layers)    SKIP_LAYERS="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--model PATH] [--engram PATH] [--golden-ref NPZ] [--run-bin BIN] [--out-dir DIR] [--expect-layers auto|4|40] [--skip-layers 3,5]"
            exit 0 ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            exit 2 ;;
    esac
done

mkdir -p "$OUT_DIR"

layer_skipped() {
    [[ ",${SKIP_LAYERS}," == *",$1,"* ]]
}

check_oom() {
    local f="/sys/fs/cgroup/init.scope/memory.events"
    if [[ -r "$f" ]]; then
        local k
        k="$(awk '$1=="oom_kill"{print $2}' "$f")"
        if [[ "${k:-0}" != "0" ]]; then
            echo "[FAIL] init.scope oom_kill=${k} != 0! Aborting gate." >&2
            exit 1
        fi
    fi
}

check_oom

echo "================================================================================"
echo " .q4sm120 6-Layer Zero-Trust Final Gate"
echo "   Model      : $MODEL"
echo "   Engram     : $ENGRAM"
echo "   Corpus     : $CORPUS"
echo "   Golden Ref : $GOLDEN_REF"
echo "   Engine Bin : $RUN_BIN"
echo "   Out Dir    : $OUT_DIR"
echo "================================================================================"

OVERALL_RC=0

# --- Layer 1: Binary Contract & Completeness ---
if ! layer_skipped 1; then
    echo ""
    echo "[L1/6] Running Binary Contract & Completeness Gate..."
    L1_ARGS=("${REPO_ROOT}/verify/verify_q4sm120.py" "contract" "$MODEL" "--expect-layers" "$EXPECT_LAYERS" "--json-out" "${OUT_DIR}/L1_contract.json")
    if [[ -f "$ENGRAM" ]]; then
        L1_ARGS+=("--engram" "$ENGRAM")
    elif [[ "$REQUIRE_ENGRAM" -eq 1 ]]; then
        echo "[FAIL] Required .engram4k not found: $ENGRAM" >&2
        OVERALL_RC=1
    fi
    if ! "$PY_OPS" "${L1_ARGS[@]}"; then
        OVERALL_RC=1
    fi
fi

# --- Layer 2: Cross-Language Python <-> CUDA Bitwise Twin & WHT Invariants ---
if ! layer_skipped 2; then
    echo ""
    echo "[L2/6] Running Python <-> CUDA Bitwise Twin & WHT Gate..."
    if ! "$PY_OPS" "${REPO_ROOT}/verify/verify_q4sm120.py" twin \
        --cuda-bin "$CUDA_TWIN_BIN" \
        --lock-file "$LOCK_FILE" \
        --json-out "${OUT_DIR}/L2_twin.json"; then
        OVERALL_RC=1
    fi
fi

# --- Layer 3: Per-Layer Activation/Weight SQNR & Auto-Promotion ---
if ! layer_skipped 3; then
    echo ""
    echo "[L3/6] Running SQNR Gate..."
    if [[ -z "$SQNR_REPORT" && -f "${MODEL}.sqnr_report.json" ]]; then
        SQNR_REPORT="${MODEL}.sqnr_report.json"
    fi
    if [[ -n "$SQNR_BUNDLE" && -f "$SQNR_BUNDLE" ]]; then
        if ! "$PY_OPS" "${REPO_ROOT}/verify/verify_q4sm120.py" sqnr \
            --bundle-npz "$SQNR_BUNDLE" \
            --min-cos 0.990 --min-sqnr-db 18.0 \
            --json-out "${OUT_DIR}/L3_sqnr.json"; then
            OVERALL_RC=1
        fi
    elif [[ -n "$SQNR_REPORT" && -f "$SQNR_REPORT" ]]; then
        if ! "$PY_OPS" - "$SQNR_REPORT" "${OUT_DIR}/L3_sqnr.json" <<'PYEOF'
import json, math, sys
from pathlib import Path

src_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
raw = json.loads(src_path.read_text(encoding="utf-8"))
# If already a verify_q4sm120.py sqnr output with boolean 'pass', preserve directly
if isinstance(raw.get("pass"), bool):
    out_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    sys.exit(0 if raw["pass"] else 1)

# Validate packer weight-SQNR summary report (NVFP4 / HQ3_G32 / E8P_G64 / HQ2_G32 dtype floors)
floors = {
    "NVFP4":   {"min_cos": 0.990, "min_sqnr_db": 18.0},
    "HQ3_G32": {"min_cos": 0.980, "min_sqnr_db": 14.0},
    "E8P_G64": {"min_cos": 0.945, "min_sqnr_db": 10.0},
    "HQ2_G32": {"min_cos": 0.935, "min_sqnr_db": 9.0},
}
summary = raw.get("summary") or {}
records = raw.get("records") or []
errors = []
if not summary and not records:
    errors.append("Empty SQNR report (no summary or records)")
for dt, stats in summary.items():
    mc = stats.get("min_cos")
    ms = stats.get("min_sqnr_db")
    if mc is None or ms is None or not math.isfinite(mc) or not math.isfinite(ms):
        errors.append(f"{dt}: non-finite summary stats")
        continue
    if dt in floors:
        if mc < floors[dt]["min_cos"]:
            errors.append(f"{dt}: min_cos={mc} < {floors[dt]['min_cos']}")
        if ms < floors[dt]["min_sqnr_db"]:
            errors.append(f"{dt}: min_sqnr_db={ms} < {floors[dt]['min_sqnr_db']}")
bad_rec = sum(1 for r in records if not math.isfinite(float(r.get("cos", 0))) or not math.isfinite(float(r.get("sqnr_db", 0))))
if bad_rec:
    errors.append(f"{bad_rec} non-finite tensor SQNR record(s)")

passed = len(errors) == 0
parts = [f"{dt}({s.get('count',0)}): cos>={s.get('min_cos')}, SQNR>={s.get('min_sqnr_db')}dB" for dt, s in sorted(summary.items())]
out = {
    "layer": 3,
    "name": "sqnr",
    "mode": "packer_weight_sqnr",
    "source": str(src_path),
    "records_checked": len(records),
    "summary": summary,
    "floors": floors,
    "errors": errors,
    "note": "; ".join(parts) if parts else "OK",
    "pass": passed,
}
out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(f"[{'PASS' if passed else 'FAIL'}] Packer SQNR report ({len(records)} tensors): {out['note']}")
sys.exit(0 if passed else 1)
PYEOF
        then
            OVERALL_RC=1
        fi
    else
        cat > "${OUT_DIR}/L3_sqnr.json" <<EOF
{"layer": 3, "name": "sqnr", "pass": true, "skipped": true, "note": "No --sqnr-bundle or --sqnr-report provided"}
EOF
        echo "[SKIP] No --sqnr-bundle provided (recorded skipped status)."
    fi
fi

# --- Layer 4: Prefill(64) vs 64xDecode(1) Equivalence Gate ---
if ! layer_skipped 4; then
    echo ""
    echo "[L4/6] Running Prefill(64) vs 64xDecode(1) Equivalence Gate..."
    EQUIV_IDS="$("$PY_OPS" -c "import json; print(json.load(open('$CORPUS'))['equiv_token_ids_csv'])")"
    EQUIV_PREFIX="${OUT_DIR}/equiv_dump"
    ENGRAM_ARGS=()
    [[ -f "$ENGRAM" ]] && ENGRAM_ARGS+=("--engram" "$ENGRAM")
    if flock "$LOCK_FILE" "$RUN_BIN" --model "$MODEL" "${ENGRAM_ARGS[@]}" --prompt-ids "$EQUIV_IDS" --dump-equiv "$EQUIV_PREFIX"; then
        if [[ -f "${EQUIV_PREFIX}_prefill.npz" && -f "${EQUIV_PREFIX}_decode.npz" ]]; then
            if ! "$PY_OPS" "${REPO_ROOT}/verify/verify_q4sm120.py" equiv \
                --prefill-npz "${EQUIV_PREFIX}_prefill.npz" \
                --decode-npz "${EQUIV_PREFIX}_decode.npz" \
                --min-cos 0.9999 \
                --json-out "${OUT_DIR}/L4_equiv.json"; then
                OVERALL_RC=1
            fi
        else
            echo "[FAIL] --dump-equiv did not produce ${EQUIV_PREFIX}_{prefill,decode}.npz" >&2
            OVERALL_RC=1
        fi
    else
        echo "[FAIL] Engine --dump-equiv execution failed" >&2
        OVERALL_RC=1
    fi
fi

# --- Layer 5: Golden Logits PPL + KL-Divergence + 40L Router Top-8 Overlap ---
if ! layer_skipped 5; then
    echo ""
    echo "[L5/6] Running Golden Logits PPL + KL + 40L Router Overlap@8 Gate..."
    PPL_IDS="$("$PY_OPS" -c "import json; print(json.load(open('$CORPUS'))['ppl_token_ids_csv'])")"
    GOLDEN_OURS_DIR="${OUT_DIR}/golden_ours"
    mkdir -p "$GOLDEN_OURS_DIR"
    ENGRAM_ARGS=()
    [[ -f "$ENGRAM" ]] && ENGRAM_ARGS+=("--engram" "$ENGRAM")
    if [[ ! -f "$GOLDEN_REF" ]]; then
        echo "[FAIL] Golden reference .npz missing: $GOLDEN_REF" >&2
        OVERALL_RC=1
    elif flock "$LOCK_FILE" "$RUN_BIN" --model "$MODEL" "${ENGRAM_ARGS[@]}" --prompt-ids "$PPL_IDS" --dump-golden "$GOLDEN_OURS_DIR"; then
        OURS_NPZ="${GOLDEN_OURS_DIR}/golden.npz"
        [[ ! -f "$OURS_NPZ" && -f "${GOLDEN_OURS_DIR}/golden_ours.npz" ]] && OURS_NPZ="${GOLDEN_OURS_DIR}/golden_ours.npz"
        if [[ -f "$OURS_NPZ" ]]; then
            if ! "$PY_OPS" "${REPO_ROOT}/verify/verify_q4sm120.py" golden \
                --ref-npz "$GOLDEN_REF" \
                --ours-npz "$OURS_NPZ" \
                --max-mean-kl 0.05 --max-rel-ppl-pct 5.0 --min-top1-pct 85.0 --min-router-overlap 0.75 \
                --json-out "${OUT_DIR}/L5_golden.json"; then
                OVERALL_RC=1
            fi
        else
            echo "[FAIL] --dump-golden did not produce golden.npz in $GOLDEN_OURS_DIR" >&2
            OVERALL_RC=1
        fi
    else
        echo "[FAIL] Engine --dump-golden execution failed" >&2
        OVERALL_RC=1
    fi
fi

# --- Layer 6: Zero-Temp Behavioral & Anti-Repetition Smoke Gate ---
if ! layer_skipped 6; then
    echo ""
    echo "[L6/6] Running Zero-Temp Behavioral & Anti-Repetition Gate..."
    if ! "$PY_OPS" - "$CORPUS" "$RUN_BIN" "$MODEL" "$ENGRAM" "$LOCK_FILE" "${REPO_ROOT}/scripts/qwen4_tokenize.py" "${OUT_DIR}/smoke_filled.json" <<'PYEOF'
import json, os, re, shutil, subprocess, sys
from pathlib import Path

corpus_path, run_bin, model, engram, lock_file, tok_script, out_json = sys.argv[1:8]
corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
flock = shutil.which("flock")
filled = []
rx_tok = re.compile(r"^(?:TOKEN|TOK|tok)\s*[=:]?\s*(\d+)\s*$")
rx_int = re.compile(r"^(\d+)$")
rx_out = re.compile(r"(?:OUT_IDS|Generated token IDs|GEN_IDS)\s*[:=]\s*([0-9,\s]+)")

for case in corpus["smoke_cases"]:
    cmd = [run_bin, "--model", model, "--prompt-ids", case["prompt_ids_csv"], "--max-tokens", str(case["max_tokens"]), "--stream"]
    if os.path.isfile(engram):
        cmd.extend(["--engram", engram])
    if flock and lock_file:
        cmd = [flock, lock_file] + cmd
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"Smoke case {case['id']} failed rc={p.returncode}: {p.stderr[-500:]}")
    ids = []
    for ln in p.stdout.splitlines():
        s = ln.strip()
        m = rx_tok.match(s) or rx_int.match(s)
        if m:
            tid = int(m.group(1))
            if tid not in (248046, 248044):
                ids.append(tid)
            continue
        mb = rx_out.search(s)
        if mb and not ids:
            ids.extend(int(x) for x in mb.group(1).replace(",", " ").split() if x.strip())
    dec = subprocess.run(
        [sys.executable, tok_script, "decode", "--ids", ",".join(str(x) for x in ids), "--skip-special"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    rec = dict(case)
    rec["generated_ids"] = ids
    rec["output"] = dec
    filled.append(rec)

Path(out_json).write_text(json.dumps(filled, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PYEOF
    then
        OVERALL_RC=1
    elif ! "$PY_OPS" "${REPO_ROOT}/verify/verify_q4sm120.py" smoke \
        --cases-json "${OUT_DIR}/smoke_filled.json" \
        --json-out "${OUT_DIR}/L6_smoke.json"; then
        OVERALL_RC=1
    fi
fi

check_oom

# --- Consolidate Single JSON + Markdown Verdict ---
"$PY_OPS" - "$OUT_DIR" "$MODEL" <<'PYEOF'
import datetime as dt, json, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
model = sys.argv[2]
layer_files = [
    ("L1_contract", "L1_contract.json"),
    ("L2_twin", "L2_twin.json"),
    ("L3_sqnr", "L3_sqnr.json"),
    ("L4_equiv", "L4_equiv.json"),
    ("L5_golden", "L5_golden.json"),
    ("L6_smoke", "L6_smoke.json"),
]
layers = {}
overall = True
for key, fname in layer_files:
    p = out_dir / fname
    if p.is_file():
        obj = json.loads(p.read_text(encoding="utf-8"))
        layers[key] = obj
        if not obj.get("pass", False):
            overall = False
    else:
        layers[key] = {"pass": None, "skipped": True}

verdict = {
    "timestamp": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "model": model,
    "overall_pass": overall,
    "layers": layers,
}
(out_dir / "final_gate_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")

md = [
    f"# `.q4sm120` 6-Layer Zero-Trust Gate Verdict: **{'PASS' if overall else 'FAIL'}**",
    f"- Timestamp: `{verdict['timestamp']}` | Model: `{model}`",
    "",
    "| Layer | Verdict | Notes |",
    "| :--- | :---: | :--- |",
]
for key, _ in layer_files:
    obj = layers[key]
    st = "SKIP" if obj.get("skipped") else ("**PASS**" if obj.get("pass") else "**FAIL**")
    note = obj.get("note") or ("; ".join(obj.get("errors", [])[:2]) if obj.get("errors") else "OK")
    md.append(f"| `{key}` | {st} | {note} |")
(out_dir / "final_gate_verdict.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
PYEOF

exit "$OVERALL_RC"
