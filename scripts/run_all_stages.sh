#!/usr/bin/env bash
# ==============================================================================
# qwen4-sm120 Full-Stack Iron Judge Runner (Stages 1 ~ 5 + PyTorch 4L Referee)
#
# Usage (from repo root):
#   bash scripts/run_all_stages.sh
#
# Options:
#   --jobs <1|2>         Ninja/nvcc build parallelism (default: 2; max: 2 for 15 GiB RAM)
#   --fail-fast          Stop immediately on first failed stage (default: run all & summarize)
#   --skip-verify-py     Skip Stage 5.2 PyTorch verify/verify_4layer.py check
#   --stages <csv>       Comma-separated subset of targets, e.g. bench_gemm_bf16,bench_gdn
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WIN_ROOT="${QWEN4_WIN_ROOT:-${REPO_ROOT}}"
WSL_ROOT="${QWEN4_WSL_ROOT:-${REPO_ROOT}}"
JOBS=2
FAIL_FAST=0
SKIP_VERIFY_PY=0
CUSTOM_STAGES=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --jobs|-j)
            if [[ $# -lt 2 ]]; then
                echo "[ERROR] --jobs requires 1 or 2" >&2
                exit 1
            fi
            JOBS="$2"
            shift 2
            ;;
        --jobs=*)
            JOBS="${1#*=}"
            shift
            ;;
        --fail-fast)
            FAIL_FAST=1
            shift
            ;;
        --skip-verify-py)
            SKIP_VERIFY_PY=1
            shift
            ;;
        --stages)
            if [[ $# -lt 2 ]]; then
                echo "[ERROR] --stages requires a comma-separated list of targets" >&2
                exit 1
            fi
            CUSTOM_STAGES="$2"
            shift 2
            ;;
        --stages=*)
            CUSTOM_STAGES="${1#*=}"
            shift
            ;;
        -h|--help)
            sed -n '2,15p' "$0"
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [[ "$JOBS" != "1" && "$JOBS" != "2" ]]; then
    echo "[ERROR] --jobs must be 1 or 2 (got '$JOBS') to protect 15 GiB WSL2 host RAM." >&2
    exit 1
fi

# Default ordered serial execution across Stages 1 ~ 5
DEFAULT_TARGETS=(
    "bench_gemv_v5"
    "bench_gemm_bf16"
    "bench_gemm_lowbit"
    "bench_gdn"
    "bench_qsa"
    "bench_fusion"
    "bench_moe_system"
)

if [[ -n "$CUSTOM_STAGES" ]]; then
    IFS=',' read -r -a TARGETS <<< "$CUSTOM_STAGES"
else
    TARGETS=("${DEFAULT_TARGETS[@]}")
fi

# Accumulate logs outside $WSL_ROOT first so build_and_judge.sh's `rsync --delete`
# never deletes earlier stage logs mid-run; mirror to BOTH Windows and WSL logs/ dirs.
TMP_LOG_DIR="/tmp/qwen4_all_stages_logs"
rm -rf "$TMP_LOG_DIR"
mkdir -p "$TMP_LOG_DIR"
mkdir -p "$WIN_ROOT/logs"

TMP_REPORT="$TMP_LOG_DIR/all_stages_report.txt"
WIN_REPORT="$WIN_ROOT/logs/all_stages_report.txt"
WSL_REPORT="$WSL_ROOT/logs/all_stages_report.txt"

# Stage a clean LF copy of build_and_judge.sh in /tmp so CRLF on /mnt/c never breaks bash
JUDGE_SCRIPT="/tmp/qwen4_build_and_judge.sh"
if [[ ! -f "$WIN_ROOT/scripts/build_and_judge.sh" ]]; then
    echo "[FAIL] Missing $WIN_ROOT/scripts/build_and_judge.sh" >&2
    exit 1
fi
sed 's/\r$//' "$WIN_ROOT/scripts/build_and_judge.sh" > "$JUDGE_SCRIPT"
chmod +x "$JUDGE_SCRIPT"

check_wsl_health() {
    local phase="$1"
    echo "--------------------------------------------------------------------------------"
    echo "[HEALTH CHECK] $phase | $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "--------------------------------------------------------------------------------"
    free -h
    local oom_file="/sys/fs/cgroup/init.scope/memory.events"
    if [[ -r "$oom_file" ]]; then
        cat "$oom_file"
        local oom_kill
        oom_kill="$(awk '$1=="oom_kill"{print $2}' "$oom_file")"
        if [[ "${oom_kill:-0}" != "0" ]]; then
            echo "[FAIL] init.scope oom_kill=${oom_kill} != 0! WSL2 cgroup poisoned; aborting." >&2
            return 1
        fi
        echo "[PASS] init.scope oom_kill=0."
    else
        echo "[WARN] Could not read $oom_file"
    fi
    return 0
}

sync_reports() {
    cp -f "$TMP_REPORT" "$WIN_REPORT"
    mkdir -p "$WSL_ROOT/logs"
    cp -f "$TMP_REPORT" "$WSL_REPORT"
}

find_torch_python() {
    local bench_dir="${QWEN4_BENCH_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/qwen4-sm120-bench}"
    local candidates=(
        "${QWEN4_TORCH_PYTHON:-}"
        "${bench_dir}/.venv/bin/python"
        "${bench_dir}/venv/bin/python"
        "${HOME}/.local/bin/python3.12"
        "$(command -v python3.12 || true)"
        "$(command -v python3 || true)"
    )
    for py in "${candidates[@]}"; do
        if [[ -n "$py" && -x "$py" ]]; then
            if "$py" -c "import torch, numpy" >/dev/null 2>&1; then
                echo "$py"
                return 0
            fi
        fi
    done
    # Fallback search for any venv python with torch under $HOME
    local found
    found="$(find "${HOME}" -maxdepth 4 \( -type f -o -type l \) \( -name python -o -name python3 \) 2>/dev/null | head -n 20 || true)"
    for py in $found; do
        if [[ -x "$py" ]] && "$py" -c "import torch, numpy" >/dev/null 2>&1; then
            echo "$py"
            return 0
        fi
    done
    return 1
}

# ==============================================================================
# Step 0: Initial Environment, Memory, OOM, Toolchain & GPU Verification
# ==============================================================================
{
    echo "================================================================================"
    echo "qwen4-sm120 FULL-STACK IRON JUDGE REPORT (Stages 1 ~ 5, Zero cuBLAS, sm_120a)"
    echo "Started : $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "Host    : $(uname -a)"
    echo "Parallel: -j${JOBS} (serial target execution)"
    echo "Targets : ${TARGETS[*]}"
    echo "================================================================================"
    echo ""
    echo "[0/2] Initial WSL2 RAM & cgroup OOM Check"
    if ! check_wsl_health "Startup"; then
        exit 1
    fi
    echo ""
    echo "[0/2] GPU & Driver Status"
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,memory.free,temperature.gpu,power.limit --format=csv
    echo ""
    echo "[0/2] Toolchain Verification (CUDA 12.8 + g++-14 + sm_120a)"
    if [[ -f "$WIN_ROOT/env.sh" ]]; then
        sed 's/\r$//' "$WIN_ROOT/env.sh" > /tmp/qwen4_env.sh
        # shellcheck disable=SC1091
        source /tmp/qwen4_env.sh
    fi
    nvcc --version | tail -n 3
    /usr/bin/g++-14 --version | head -n 1
    cmake --version | head -n 1
    echo ""
} 2>&1 | tee "$TMP_REPORT"
sync_reports

declare -A STAGE_STATUS
declare -A STAGE_SECS
OVERALL_RC=0

# ==============================================================================
# Step 1: Serial Build, 4-Gate Audit & Cold-L2 Benchmark per Target
# ==============================================================================
for target in "${TARGETS[@]}"; do
    echo ""
    echo "################################################################################"
    echo "# STAGE TARGET: $target (-j${JOBS})"
    echo "################################################################################"

    if ! check_wsl_health "Pre-$target"; then
        STAGE_STATUS["$target"]="ABORT_OOM"
        STAGE_SECS["$target"]=0
        OVERALL_RC=1
        break
    fi

    stage_log="$TMP_LOG_DIR/${target}.log"
    t0="$(date +%s)"
    set +e
    "$JUDGE_SCRIPT" --only-target --target "$target" --jobs "$JOBS" 2>&1 | tee "$stage_log"
    rc=${PIPESTATUS[0]}
    set -e
    t1="$(date +%s)"
    dt=$((t1 - t0))
    STAGE_SECS["$target"]="$dt"

    if [[ "$rc" -eq 0 ]]; then
        STAGE_STATUS["$target"]="PASS"
    else
        STAGE_STATUS["$target"]="FAIL(rc=$rc)"
        OVERALL_RC=1
    fi

    # Append concise, structured per-stage summary (ptxas + red-line + bench output)
    {
        echo "================================================================================"
        echo "STAGE: $target | STATUS: ${STAGE_STATUS[$target]} | ELAPSED: ${dt}s"
        echo "================================================================================"
        python3 - "$stage_log" "$target" <<'PYEOF'
import sys

log_path, target = sys.argv[1], sys.argv[2]
lines = open(log_path, "r", encoding="utf-8", errors="replace").read().splitlines()

def extract_section(start_marker, end_markers):
    out = []
    active = False
    for ln in lines:
        if not active and start_marker in ln:
            active = True
            out.append(ln)
            continue
        if active:
            if any(m in ln for m in end_markers):
                break
            out.append(ln)
    return out

ptxas_sec = extract_section(
    "[3/5] Gate Check: ptxas -v Resource Audit",
    ["--- Raw ptxas -v reports", "[4/5] Red-Line Audit"],
)
audit_lines = [
    ln for ln in lines
    if ("[PASS] All compiled kernels verified" in ln
        or "[FAIL] ptxas gate violated" in ln
        or "[PASS] libqwen4_sm120.a is clean" in ln
        or "[FAIL] Forbidden third-party" in ln
        or "error:" in ln.lower())
]
bench_sec = extract_section("[5/5] Running Iron Judge:", ["[NCU] Profiling"])

if ptxas_sec:
    print("--- ptxas -v Resource Table ---")
    for ln in ptxas_sec:
        print(ln)
if audit_lines:
    print("--- Gate Verdict Lines ---")
    for ln in audit_lines[:20]:
        print("  " + ln)
if bench_sec:
    print("--- Accuracy & Performance Summary ---")
    for ln in bench_sec:
        print(ln)
elif not ptxas_sec:
    print("--- Build / Failure Tail (last 40 lines) ---")
    for ln in lines[-40:]:
        print(ln)
PYEOF
        echo ""
    } >> "$TMP_REPORT"

    cp -f "$stage_log" "$WIN_ROOT/logs/${target}.log"
    sync_reports

    if [[ "$rc" -ne 0 && "$FAIL_FAST" -eq 1 ]]; then
        echo "[FAIL-FAST] Stopping because $target failed (rc=$rc)." >&2
        break
    fi
done

# ==============================================================================
# Step 2: Stage 5.2 PyTorch FP32 Layer-by-Layer Referee (verify/verify_4layer.py)
# ==============================================================================
VERIFY_STATUS="SKIPPED"
VERIFY_SECS=0
if [[ "$SKIP_VERIFY_PY" -eq 0 && -f "$WSL_ROOT/verify/verify_4layer.py" && -x "$WSL_ROOT/build/bench_moe_system" ]]; then
    echo ""
    echo "################################################################################"
    echo "# STAGE 5.2 VERIFY: bench_moe_system --verify-4layer + verify/verify_4layer.py"
    echo "################################################################################"
    verify_log="$TMP_LOG_DIR/verify_4layer.log"
    dump_dir="/tmp/qwen4_verify_4layer_dump"
    rm -rf "$dump_dir"
    mkdir -p "$dump_dir"

    t0="$(date +%s)"
    if "$WSL_ROOT/build/bench_moe_system" --help 2>&1 | grep -q "verify-4layer" \
       || grep -q "verify-4layer" "$WSL_ROOT/bench/bench_moe_system.cu" 2>/dev/null; then
        PY_TORCH="$(find_torch_python || true)"
        if [[ -z "$PY_TORCH" ]]; then
            echo "[WARN] No Python with PyTorch+NumPy found; cannot run verify/verify_4layer.py." | tee "$verify_log"
            VERIFY_STATUS="WARN_NO_TORCH"
            OVERALL_RC=1
        else
            set +e
            (
                echo "[1/2] Dumping 4-layer GPU outputs via: $WSL_ROOT/build/bench_moe_system --verify-4layer $dump_dir"
                "$WSL_ROOT/build/bench_moe_system" --verify-4layer "$dump_dir"
                dump_rc=$?
                if [[ "$dump_rc" -ne 0 ]]; then
                    echo "[FAIL] bench_moe_system --verify-4layer exited with rc=$dump_rc"
                    exit "$dump_rc"
                fi
                echo "[2/2] Running PyTorch FP32 referee via: $PY_TORCH $WSL_ROOT/verify/verify_4layer.py $dump_dir"
                "$PY_TORCH" "$WSL_ROOT/verify/verify_4layer.py" "$dump_dir"
            ) 2>&1 | tee "$verify_log"
            vrc=${PIPESTATUS[0]}
            set -e
            if [[ "$vrc" -eq 0 ]]; then
                VERIFY_STATUS="PASS"
            else
                VERIFY_STATUS="FAIL(rc=$vrc)"
                OVERALL_RC=1
            fi
        fi
    else
        echo "[SKIP] bench_moe_system does not yet expose --verify-4layer (Stage 5.2 pending)." | tee "$verify_log"
        VERIFY_STATUS="PENDING_5.2"
    fi
    t1="$(date +%s)"
    VERIFY_SECS=$((t1 - t0))

    {
        echo "================================================================================"
        echo "STAGE: verify_4layer.py (5.2 PyTorch Referee) | STATUS: ${VERIFY_STATUS} | ELAPSED: ${VERIFY_SECS}s"
        echo "================================================================================"
        cat "$verify_log"
        echo ""
    } >> "$TMP_REPORT"
    cp -f "$verify_log" "$WIN_ROOT/logs/verify_4layer.log"
    sync_reports
fi

# ==============================================================================
# Final Scoreboard & Dual-Location Persistence
# ==============================================================================
{
    echo "================================================================================"
    echo "FINAL IRON JUDGE SCOREBOARD (Finished: $(date '+%Y-%m-%d %H:%M:%S %Z'))"
    echo "================================================================================"
    printf "  %-28s | %-14s | %8s\n" "Stage Target" "Status" "Elapsed"
    printf "  %-28s-+-%-14s-+-%8s\n" "----------------------------" "--------------" "--------"
    for target in "${TARGETS[@]}"; do
        printf "  %-28s | %-14s | %7ss\n" "$target" "${STAGE_STATUS[$target]:-NOT_RUN}" "${STAGE_SECS[$target]:-0}"
    done
    printf "  %-28s | %-14s | %7ss\n" "verify/verify_4layer.py" "$VERIFY_STATUS" "$VERIFY_SECS"
    echo "--------------------------------------------------------------------------------"
    echo "Post-Run WSL2 Memory & OOM Check:"
    free -h
    if [[ -r /sys/fs/cgroup/init.scope/memory.events ]]; then
        cat /sys/fs/cgroup/init.scope/memory.events
    fi
    echo "Reports saved to:"
    echo "  WSL2   : $WSL_REPORT"
    echo "  Windows: $WIN_REPORT"
    echo "OVERALL VERDICT: $([[ "$OVERALL_RC" -eq 0 ]] && echo 'ALL PASS' || echo 'FAILED — SEE LOGS ABOVE')"
    echo "================================================================================"
} 2>&1 | tee -a "$TMP_REPORT"

sync_reports
# Mirror per-stage logs into WSL logs/ too
cp -f "$TMP_LOG_DIR/"*.log "$WSL_ROOT/logs/" 2>/dev/null || true

exit "$OVERALL_RC"
