# Historical Reports Archive (`docs/archive/`)

> **Context-Hygiene Notice (AI Agents & Contributors)**: Files in this directory are **superseded historical milestone logs, early SASS/NCU diffs, and point-in-time reviews** kept strictly for engineering archaeology. **Do NOT load `docs/archive/` into default agent context.**
>
> For current architecture, settled decisions, active format specs, and live verification reports, read [`AGENTS.md`](../../AGENTS.md), [`ARCHITECTURE.md`](../../ARCHITECTURE.md), [`docs/DECISIONS.md`](../DECISIONS.md), and [`docs/whitebox/README.md`](../whitebox/README.md).

## Archive Index

| File | Category | Historical Scope | Superseded By |
| :--- | :--- | :--- | :--- |
| `CLAUDE_OSS_REVIEW.md` | Review | Pre-hardening open-source readiness audit | `docs/whitebox/BASELINE_AUDIT_REPORT.md` & `scripts/check_repo_harness.py` |
| `oss_infra_rsi_distillation.md` | Research | Autonomous GPU kernel optimization literature distillation | `skills/gpu-kernel-opt/SKILL.md` |
| `decode_opt_verification.md` | Verification | Early synthetic 40L decode optimization verification | `docs/whitebox/VERIFICATION_REPORT.md` |
| `qwen4_40l_wb_report.md` | Milestone | Synthetic 40-layer white-box prototype benchmark | `docs/whitebox/V2_E8P_MTP_BENCH_REPORT.md` |
| `qwen4_real_e2e_report.md` | Milestone | Initial unoptimized GGUF (`UD-IQ2_XS`) 40L E2E bring-up | `docs/whitebox/VERIFICATION_REPORT.md` |
| `qwen4_real_opt_report.md` | Milestone | Optimized Same-File GGUF (`run_qwen4_real_opt`) report | `README.md` & `docs/whitebox/VERIFICATION_REPORT.md` |
| `real_iq2xs_sass_ncu_diff.md` | SASS/NCU | `UD-IQ2_XS` real-weight SASS/NCU coordinate diff | `docs/whitebox/VERIFICATION_REPORT.md` |
| `fp8_qsa_diff.md` | SASS/NCU | 2× FP8 GEMM (`4096³`) & QSA decode SASS/NCU audit | `docs/whitebox/VERIFICATION_REPORT.md` |
| `gdn_prefill_sass_ncu_diff.md` | SASS/NCU | GDN 8K prefill (`gdn_prefill_wb`) vs Infernix SASS/NCU diff | `docs/whitebox/VERIFICATION_REPORT.md` |
| `nvfp4_sass_ncu_diff.md` | SASS/NCU | NVFP4 W4A4 GEMM (`gemm_nvfp4_wb`) vs `cuBLASLt`/`QuACK` diff | `docs/whitebox/VERIFICATION_REPORT.md` |
| `q4sm120_prefill_fp8_report.md` | Milestone | `.q4sm120` 2× FP8 `QMMA.SF` grouped MoE prefill bring-up | `docs/whitebox/VERIFICATION_REPORT.md` |
| `q4sm120_decode_turbo_report.md` | Milestone | `.q4sm120` `Q8_DP4A` MoE & NVFP4 decode bandwidth report | `docs/whitebox/VERIFICATION_REPORT.md` |
| `q4sm120_mtp_report.md` | Milestone | Initial `T=3` MTP speculative verification bring-up | `docs/whitebox/V2_E8P_MTP_BENCH_REPORT.md` |
| `cpu_drafter_engram_l1_report.md` | Milestone | CPU Suffix Automaton (`SAM`) + Engram L1 cache report | `docs/whitebox/VERIFICATION_REPORT.md` |
| `q4sm120_engine_report.md` | Milestone | Legacy v1 `.q4sm120` unified engine report | `docs/whitebox/V2_E8P_MTP_BENCH_REPORT.md` |
| `q4sm120_final_release_report.md` | Milestone | `.q4sm120` v1 final assembly release snapshot | `docs/whitebox/V2_E8P_MTP_BENCH_REPORT.md` |
| `http_serving_vs_oss_report.md` | Benchmark | Initial v1 HTTP/SSE vs `ExLlamaV3` comparison snapshot | `README.md` & `docs/whitebox/VERIFICATION_REPORT.md` |
