# White-Box Specifications, Profiling & Verification (`docs/whitebox/`)

Active technical contracts, profiling audits, verification ledgers, and `sm_120a` SASS + NCU white-box tooling for `qwen4-sm120`.

> Superseded milestone logs and early per-stage diffs are archived in [`docs/archive/README.md`](../archive/README.md) (kept out of default agent context).

---

## Active Specifications, Profiling & Verification Reports

| Document | Role |
| :--- | :--- |
| [`SIX_DIM_AND_128K_VERIFICATION_REPORT.md`](SIX_DIM_AND_128K_VERIFICATION_REPORT.md) | Final 6-dimension apples-to-apples scorecard (`Same-File` vs `ik_llama.cpp`/`llama.cpp` + `Iso-Quality` `v2.3`), live `4K–125K` NIAH (`9/9` PASS), `8/8` regression, multi-session soak, and thermal soak report. |
| [`DECODE_E8P_PROFILE_REPORT.md`](DECODE_E8P_PROFILE_REPORT.md) | 40-layer `nsys` system timeline, `ncu` kernel microarchitecture audit (SMEM bank conflicts, occupancy, warp stalls), Host ASan/UBSan/TSan results, and OSS baseline git provenance. |
| [`BASELINE_AUDIT_REPORT.md`](BASELINE_AUDIT_REPORT.md) | Independent baseline hardware, hygiene, prefill-vs-decode parity, and refactoring audit. |
| [`q4sm120_format_spec.md`](q4sm120_format_spec.md) | Canonical `.q4sm120` v1 binary weight & `.engram4k` container ABI specification (4 KiB alignment, tensor directory, checksums). |
| [`q4sm120_v2_e8p_mtp_spec.md`](q4sm120_v2_e8p_mtp_spec.md) | Canonical `.q4sm120 v2` (`E8P_G64` 2 KB SMEM spherical lattice VQ + `blk.40` MTP sidecar) specification. |
| [`q4sm120_verifier_guide.md`](q4sm120_verifier_guide.md) | 6-layer deterministic zero-trust verification guide (`contract`, `twin`, `sqnr`, `equiv`, `golden`, `smoke`). |
| [`V2_E8P_MTP_BENCH_REPORT.md`](V2_E8P_MTP_BENCH_REPORT.md) | Production `.q4sm120 v2-B / v2.1 / v2.2 / v2.3` + `blk.40` MTP 40-layer benchmark & quality ablation report. |
| [`VERIFICATION_REPORT.md`](VERIFICATION_REPORT.md) | Consolidated independent hardware verification ledger (`ptxas -v`, `nm`/`ldd`, 6-layer gates, live HTTP/SSE parity). |

---

## White-Box SASS + NCU Tooling (`scripts/whitebox_diff.py`)

Zero-extra-dependency Python 3.12 CLI bundled with [`skills/gpu-kernel-opt/SKILL.md`](../../skills/gpu-kernel-opt/SKILL.md):

```bash
# 1. Inspect kernel ELF symbols & register/SMEM/stack/spill usage
python3 scripts/whitebox_diff.py list-symbols build/libqwen4_sm120.a --filter fp8

# 2. Extract sm_120a static SASS instruction mix (QMMA.SF, OMMA.SF, UTMALDG, LDSM, LDL/STL=0)
python3 scripts/whitebox_diff.py sass --bin build/run_q4sm120_final --symbol <regex> --json-out /tmp/ours_sass.json

# 3. Capture NCU dynamic hardware counters (serialized via flock /tmp/gpu_5060ti.lock)
python3 scripts/whitebox_diff.py ncu --cmd "./build/<bench> --ncu-mode" --kernel-regex <regex> \
  --launch-skip 2 --launch-count 1 --csv-out /tmp/ours.csv --json-out /tmp/ours_ncu.json

# 4. Generate side-by-side white-box coordinate diff vs reference champion
python3 scripts/whitebox_diff.py diff \
  --ours-name "Ours" --ours-bin <ours.o> --ours-symbol <rx> --ours-ncu-csv /tmp/ours.csv \
  --champ-name "Ref" --champ-sass /tmp/ref.sass --champ-symbol <rx> --champ-ncu-csv /tmp/ref.csv \
  --flops <2*M*N*K> --json-out /tmp/diff.json --md-out /tmp/diff.md
```

**Measurement Discipline**: Always pair locked-clock NCU metrics with boost-clock **Cold-L2 (`>= 3x L2`, `>= 64–96 MiB` flush)** CUDA Graph median/p95 timings, serialize GPU runs under one lock, and cap `nvcc` builds at `-j2` to keep WSL2 host RAM (`15 GiB`) at `oom_kill = 0`.
