#!/usr/bin/env python3
"""
Milestone 5.2 PyTorch FP32 Layer-by-Layer Referee for Qwen4-35B-A3B 4-Layer Super-Block:
  3 x Gated DeltaNet (Layers 0, 1, 2) + 1 x Qwen Sparse Attention (Layer 3)
  + 4 x (256-Expert Top-8 + 1 Shared NVFP4 MoE) + 4-Stream Hyper-Connections + RMSNorm

Reads the binary dump produced by `bench_moe_system --verify-4layer <dump_dir>`,
reconstructs exact OCP E2M1 + E4M3FN NVFP4 weights in PyTorch FP32, runs the
exact 4-layer Qwen4 forward pass across all decode steps, and checks per-layer
(and per-subblock: GDN/QSA & MoE) max_abs_err and cosine_similarity.
"""

import json
import math
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F


# Exact OCP E2M1 lookup table (nibbles 0..15)
_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _build_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = (b >> 7) & 1
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 15 and mant == 7:
            lut[b] = np.nan
            continue
        if exp == 0:
            mag = float(mant) / 512.0
        else:
            mag = (1.0 + float(mant) / 8.0) * math.ldexp(1.0, exp - 7)
        lut[b] = -mag if sign else mag
    return lut


_E4M3_LUT = _build_e4m3_lut()


def load_f32(path: str, shape: tuple) -> torch.Tensor:
    arr = np.fromfile(path, dtype=np.float32)
    expected = int(np.prod(shape))
    if arr.size != expected:
        raise ValueError(f"{path}: expected {expected} float32 elems, got {arr.size}")
    return torch.from_numpy(arr.copy()).reshape(shape)


def load_i32(path: str, shape: tuple) -> torch.Tensor:
    arr = np.fromfile(path, dtype=np.int32)
    expected = int(np.prod(shape))
    if arr.size != expected:
        raise ValueError(f"{path}: expected {expected} int32 elems, got {arr.size}")
    return torch.from_numpy(arr.copy()).reshape(shape)


def load_nvfp4_as_f32(fp4_path: str, sc_path: str, tensor_scale: float, N: int, K: int) -> torch.Tensor:
    """Exact OCP E2M1 + UE4M3 block-16 dequantization to FP32 tensor [N, K]."""
    raw_w = np.fromfile(fp4_path, dtype=np.uint8).reshape(N, K // 2)
    raw_s = np.fromfile(sc_path, dtype=np.uint8).reshape(N, K // 16)
    lo = _E2M1_LUT[raw_w & 0x0F]
    hi = _E2M1_LUT[(raw_w >> 4) & 0x0F]
    w = np.empty((N, K), dtype=np.float32)
    w[:, 0::2] = lo
    w[:, 1::2] = hi
    sc = _E4M3_LUT[raw_s] * np.float32(tensor_scale)
    w = (w.reshape(N, K // 16, 16) * sc[:, :, None]).reshape(N, K)
    return torch.from_numpy(w)


def rmsnorm_f32(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    inv_rms = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
    return x * inv_rms * gamma


def hc_rmsnorm_mix_f32(
    R_in: torch.Tensor,     # [4, H]
    gamma: torch.Tensor,    # [4, H]
    H_res: torch.Tensor,    # [4, 4]
    H_pre: torch.Tensor,    # [4]
    eps: float,
):
    Rn = rmsnorm_f32(R_in, gamma, eps)            # [4, H]
    R_out = torch.matmul(H_res, Rn)               # [4, H]
    x_out = torch.matmul(H_pre.unsqueeze(0), Rn).squeeze(0)  # [H]
    return R_out, x_out


def apply_partial_rope_f32(x: torch.Tensor, pos: int, rotary_dim: int, theta: float) -> torch.Tensor:
    """Apply standard NeoX-style half-split RoPE on first `rotary_dim` dims of [num_heads, head_dim]."""
    out = x.clone()
    half = rotary_dim // 2
    idx = torch.arange(half, dtype=torch.float64)
    freqs = 1.0 / (theta ** (2.0 * idx / float(rotary_dim)))
    angles = float(pos) * freqs
    cos_a = torch.cos(angles).to(torch.float32)
    sin_a = torch.sin(angles).to(torch.float32)
    x0 = x[:, :half]
    x1 = x[:, half:rotary_dim]
    out[:, :half] = x0 * cos_a - x1 * sin_a
    out[:, half:rotary_dim] = x0 * sin_a + x1 * cos_a
    return out


def compute_metrics(got: torch.Tensor, ref: torch.Tensor):
    g = got.to(torch.float64).reshape(-1)
    r = ref.to(torch.float64).reshape(-1)
    diff = torch.abs(g - r)
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    max_ref = float(torch.abs(r).max().item())
    denom = float(torch.linalg.norm(g).item() * torch.linalg.norm(r).item())
    cos = float(torch.dot(g, r).item() / denom) if denom > 0.0 else 1.0
    non_finite = int((~torch.isfinite(g)).sum().item() + (~torch.isfinite(r)).sum().item())
    return max_abs, mean_abs, max_ref, cos, non_finite


def verify_4layer(dump_dir: str) -> int:
    meta_path = os.path.join(dump_dir, "meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    H = int(meta["hidden_size"])
    I = int(meta["moe_intermediate_size"])
    E = int(meta["num_experts"])
    top_k = int(meta["top_k"])
    hc = int(meta["hc_count"])
    num_layers = int(meta["num_layers"])
    num_steps = int(meta["num_steps"])
    eps = float(meta["rms_norm_eps"])

    # GDN dims
    Hk = int(meta["gdn_num_key_heads"])
    Hv = int(meta["gdn_num_value_heads"])
    Dk = int(meta["gdn_key_head_dim"])
    Dv = int(meta["gdn_value_head_dim"])
    conv_k = int(meta["gdn_conv_kernel"])
    C_conv = Hk * Dk + Hk * Dk + Hv * Dv  # 8192

    # QSA dims
    Hq = int(meta["qsa_num_q_heads"])
    Hkv = int(meta["qsa_num_kv_heads"])
    D_qsa = int(meta["qsa_head_dim"])
    rotary_dim = int(meta["qsa_rotary_dim"])
    rope_theta = float(meta["qsa_rope_theta"])
    qsa_init_kv = int(meta.get("qsa_init_kv_len", 0))

    print("================================================================================")
    print(f"[5.2 PyTorch FP32 Referee] 4-Layer Qwen4 Super-Block ({num_layers}L x {num_steps} steps)")
    print(f"  H={H}, I={I}, E={E}, top_k={top_k}, HC={hc}, GDN(Hk={Hk},Hv={Hv},D={Dk}), QSA(Hq={Hq},Hkv={Hkv},D={D_qsa})")
    print("================================================================================")

    R_init = load_f32(os.path.join(dump_dir, "R_init.bin"), (num_steps, hc, H))

    # Load per-layer weights
    layers = []
    for l in range(num_layers):
        lmeta = meta["layers"][l]
        ltype = lmeta["type"]
        ldir = os.path.join(dump_dir, f"layer_{l}")
        ld = {
            "type": ltype,
            "gamma_attn": load_f32(os.path.join(ldir, "gamma_attn.bin"), (hc, H)),
            "H_res_attn": load_f32(os.path.join(ldir, "H_res_attn.bin"), (hc, hc)),
            "H_pre_attn": load_f32(os.path.join(ldir, "H_pre_attn.bin"), (hc,)),
            "H_post_attn": load_f32(os.path.join(ldir, "H_post_attn.bin"), (hc,)),
            "gamma_moe": load_f32(os.path.join(ldir, "gamma_moe.bin"), (hc, H)),
            "H_res_moe": load_f32(os.path.join(ldir, "H_res_moe.bin"), (hc, hc)),
            "H_pre_moe": load_f32(os.path.join(ldir, "H_pre_moe.bin"), (hc,)),
            "H_post_moe": load_f32(os.path.join(ldir, "H_post_moe.bin"), (hc,)),
            "W_router": load_f32(os.path.join(ldir, "W_router.bin"), (E, H)),
            "shared_weight": float(lmeta["shared_weight"]),
        }

        if ltype == "gdn":
            ld["W_qkv"] = load_nvfp4_as_f32(
                os.path.join(ldir, "W_qkv_fp4.bin"), os.path.join(ldir, "W_qkv_sc.bin"),
                float(lmeta["W_qkv_ts"]), C_conv, H)
            ld["W_z"] = load_nvfp4_as_f32(
                os.path.join(ldir, "W_z_fp4.bin"), os.path.join(ldir, "W_z_sc.bin"),
                float(lmeta["W_z_ts"]), Hv * Dv, H)
            ld["W_o"] = load_nvfp4_as_f32(
                os.path.join(ldir, "W_o_fp4.bin"), os.path.join(ldir, "W_o_sc.bin"),
                float(lmeta["W_o_ts"]), H, Hv * Dv)
            ld["W_a"] = load_f32(os.path.join(ldir, "W_a.bin"), (Hv, H))
            ld["W_b"] = load_f32(os.path.join(ldir, "W_b.bin"), (Hv, H))
            ld["A_log"] = load_f32(os.path.join(ldir, "A_log.bin"), (Hv,))
            ld["dt_bias"] = load_f32(os.path.join(ldir, "dt_bias.bin"), (Hv,))
            ld["conv_w"] = load_f32(os.path.join(ldir, "conv_w.bin"), (conv_k, C_conv))
            ld["conv_b"] = load_f32(os.path.join(ldir, "conv_b.bin"), (C_conv,))
            ld["gdn_state"] = torch.zeros((Hv, Dv, Dk), dtype=torch.float32)
            ld["conv_state"] = torch.zeros((conv_k, C_conv), dtype=torch.float32)
        elif ltype == "qsa":
            ld["W_q"] = load_nvfp4_as_f32(
                os.path.join(ldir, "W_q_fp4.bin"), os.path.join(ldir, "W_q_sc.bin"),
                float(lmeta["W_q_ts"]), Hq * D_qsa, H)
            ld["W_k"] = load_nvfp4_as_f32(
                os.path.join(ldir, "W_k_fp4.bin"), os.path.join(ldir, "W_k_sc.bin"),
                float(lmeta["W_k_ts"]), Hkv * D_qsa, H)
            ld["W_v"] = load_nvfp4_as_f32(
                os.path.join(ldir, "W_v_fp4.bin"), os.path.join(ldir, "W_v_sc.bin"),
                float(lmeta["W_v_ts"]), Hkv * D_qsa, H)
            ld["W_o"] = load_nvfp4_as_f32(
                os.path.join(ldir, "W_o_fp4.bin"), os.path.join(ldir, "W_o_sc.bin"),
                float(lmeta["W_o_ts"]), H, Hq * D_qsa)
            if qsa_init_kv > 0:
                ld["k_cache"] = load_f32(os.path.join(ldir, "k_cache_init.bin"), (qsa_init_kv, Hkv, D_qsa))
                ld["v_cache"] = load_f32(os.path.join(ldir, "v_cache_init.bin"), (qsa_init_kv, Hkv, D_qsa))
            else:
                ld["k_cache"] = torch.zeros((0, Hkv, D_qsa), dtype=torch.float32)
                ld["v_cache"] = torch.zeros((0, Hkv, D_qsa), dtype=torch.float32)
        else:
            raise ValueError(f"Unknown layer type: {ltype}")

        # Shared expert
        ld["shared_Wg"] = load_nvfp4_as_f32(
            os.path.join(ldir, "shared_Wg_fp4.bin"), os.path.join(ldir, "shared_Wg_sc.bin"),
            float(lmeta["shared_gu_ts"]), I, H)
        ld["shared_Wu"] = load_nvfp4_as_f32(
            os.path.join(ldir, "shared_Wu_fp4.bin"), os.path.join(ldir, "shared_Wu_sc.bin"),
            float(lmeta["shared_gu_ts"]), I, H)
        ld["shared_Wd"] = load_nvfp4_as_f32(
            os.path.join(ldir, "shared_Wd_fp4.bin"), os.path.join(ldir, "shared_Wd_sc.bin"),
            float(lmeta["shared_d_ts"]), H, I)

        # Routed active experts dictionary
        experts = {}
        for einfo in lmeta["active_experts"]:
            eid = int(einfo["id"])
            experts[eid] = (
                load_nvfp4_as_f32(
                    os.path.join(ldir, f"exp_{eid}_Wg_fp4.bin"),
                    os.path.join(ldir, f"exp_{eid}_Wg_sc.bin"),
                    float(einfo["gu_ts"]), I, H),
                load_nvfp4_as_f32(
                    os.path.join(ldir, f"exp_{eid}_Wu_fp4.bin"),
                    os.path.join(ldir, f"exp_{eid}_Wu_sc.bin"),
                    float(einfo["gu_ts"]), I, H),
                load_nvfp4_as_f32(
                    os.path.join(ldir, f"exp_{eid}_Wd_fp4.bin"),
                    os.path.join(ldir, f"exp_{eid}_Wd_sc.bin"),
                    float(einfo["d_ts"]), H, I),
            )
        ld["experts"] = experts

        # Load GPU outputs for comparison
        ld["gpu_out"] = load_f32(os.path.join(ldir, "gpu_layer_out.bin"), (num_steps, hc, H))
        ld["gpu_attn"] = load_f32(os.path.join(ldir, "gpu_attn_out.bin"), (num_steps, H))
        ld["gpu_moe"] = load_f32(os.path.join(ldir, "gpu_moe_out.bin"), (num_steps, H))
        ld["gpu_topk_ids"] = load_i32(os.path.join(ldir, "gpu_topk_ids.bin"), (num_steps, top_k))
        layers.append(ld)

    # Run PyTorch FP32 reference across all steps & layers
    ref_layer_outs = [torch.zeros((num_steps, hc, H), dtype=torch.float32) for _ in range(num_layers)]
    ref_attn_outs = [torch.zeros((num_steps, H), dtype=torch.float32) for _ in range(num_layers)]
    ref_moe_outs = [torch.zeros((num_steps, H), dtype=torch.float32) for _ in range(num_layers)]
    router_id_matches = [0 for _ in range(num_layers)]

    for t in range(num_steps):
        R = R_init[t]  # [4, H]
        ring_pos = t & 3
        for l in range(num_layers):
            ld = layers[l]

            # 1. Pre-Attention HC + RMSNorm
            R_mid, x_attn = hc_rmsnorm_mix_f32(R, ld["gamma_attn"], ld["H_res_attn"], ld["H_pre_attn"], eps)

            # 2. Sequence Mixer (GDN or QSA)
            if ld["type"] == "gdn":
                qkv_raw = torch.mv(ld["W_qkv"], x_attn)  # [8192]
                a_raw = torch.mv(ld["W_a"], x_attn)      # [32]
                b_raw = torch.mv(ld["W_b"], x_attn)      # [32]
                z_gate = torch.mv(ld["W_z"], x_attn)     # [4096]

                # Causal W=4 ring-buffer short conv1d + SiLU (exact sequence.cuh contract)
                cs = ld["conv_state"]
                cs[ring_pos] = qkv_raw
                x_t3 = cs[(ring_pos + 1) & 3]
                x_t2 = cs[(ring_pos + 2) & 3]
                x_t1 = cs[(ring_pos + 3) & 3]
                x_t0 = cs[ring_pos]
                cw = ld["conv_w"]
                conv_pre = cw[0] * x_t3 + cw[1] * x_t2 + cw[2] * x_t1 + cw[3] * x_t0 + ld["conv_b"]
                qkv = F.silu(conv_pre)

                q = qkv[:Hk * Dk].reshape(Hk, Dk)
                k = qkv[Hk * Dk:2 * Hk * Dk].reshape(Hk, Dk)
                v = qkv[2 * Hk * Dk:].reshape(Hv, Dv)

                # Gated DeltaNet exact recurrence (matches sequence.cuh gdn_decode_fused)
                g = -torch.exp(ld["A_log"]) * F.softplus(a_raw + ld["dt_bias"])  # [Hv]
                beta = torch.sigmoid(b_raw)                                       # [Hv]
                scale = 1.0 / math.sqrt(float(Dk))

                q_hat = q / torch.sqrt(torch.sum(q * q, dim=-1, keepdim=True) + eps)
                k_hat = k / torch.sqrt(torch.sum(k * k, dim=-1, keepdim=True) + eps)

                S = ld["gdn_state"]  # [Hv, Dv, Dk]
                o_list = []
                for hv in range(Hv):
                    hk = hv // (Hv // Hk)
                    S_dec = math.exp(float(g[hv].item())) * S[hv]
                    pred = torch.mv(S_dec, k_hat[hk])            # [Dv]
                    delta = v[hv] - pred                          # [Dv]
                    S_new = S_dec + float(beta[hv].item()) * torch.outer(delta, k_hat[hk])
                    S[hv] = S_new
                    o_list.append(torch.mv(S_new, q_hat[hk]) * scale)
                o = torch.stack(o_list, dim=0).reshape(Hv * Dv)
                o_gated = o * torch.sigmoid(z_gate)
                y_attn = torch.mv(ld["W_o"], o_gated)
            else:
                # QSA layer (Hq=16, Hkv=2, D=256, partial_rotary=64, rope_theta=1e7)
                q = torch.mv(ld["W_q"], x_attn).reshape(Hq, D_qsa)
                k = torch.mv(ld["W_k"], x_attn).reshape(Hkv, D_qsa)
                v = torch.mv(ld["W_v"], x_attn).reshape(Hkv, D_qsa)
                pos = qsa_init_kv + t
                q = apply_partial_rope_f32(q, pos, rotary_dim, rope_theta)
                k = apply_partial_rope_f32(k, pos, rotary_dim, rope_theta)
                ld["k_cache"] = torch.cat([ld["k_cache"], k.unsqueeze(0)], dim=0)
                ld["v_cache"] = torch.cat([ld["v_cache"], v.unsqueeze(0)], dim=0)

                kv_len = ld["k_cache"].shape[0]
                attn_scale = 1.0 / math.sqrt(float(D_qsa))
                gqa_ratio = Hq // Hkv
                o_heads = []
                for hq in range(Hq):
                    hkv = hq // gqa_ratio
                    k_h = ld["k_cache"][:, hkv, :]  # [kv_len, D_qsa]
                    v_h = ld["v_cache"][:, hkv, :]  # [kv_len, D_qsa]
                    scores = torch.mv(k_h, q[hq]) * attn_scale
                    probs = torch.softmax(scores, dim=0)
                    o_heads.append(torch.matmul(probs.unsqueeze(0), v_h).squeeze(0))
                attn_out = torch.stack(o_heads, dim=0).reshape(Hq * D_qsa)
                y_attn = torch.mv(ld["W_o"], attn_out)

            ref_attn_outs[l][t] = y_attn

            # 3. Post-Attention HC Residual Inject
            R_mid = R_mid + ld["H_post_attn"].unsqueeze(1) * y_attn.unsqueeze(0)

            # 4. Pre-MoE HC + RMSNorm
            R_next, x_moe = hc_rmsnorm_mix_f32(R_mid, ld["gamma_moe"], ld["H_res_moe"], ld["H_pre_moe"], eps)

            # 5. Router + Softmax + Top-8 + Renorm + 8 Routed + 1 Shared Expert
            logits = torch.mv(ld["W_router"], x_moe)
            probs = torch.softmax(logits, dim=0)
            top_vals, top_ids = torch.topk(probs, top_k, largest=True, sorted=True)
            top_weights = top_vals / torch.sum(top_vals)

            gpu_ids_t = ld["gpu_topk_ids"][t].tolist()
            ref_ids_t = top_ids.tolist()
            if set(gpu_ids_t) == set(ref_ids_t):
                router_id_matches[l] += 1

            # Evaluate using GPU's routed IDs if a tie ever swapped borderline rank, while checking match rate above
            y_moe = torch.zeros(H, dtype=torch.float32)
            for k_idx in range(top_k):
                eid = int(ref_ids_t[k_idx])
                if eid not in ld["experts"]:
                    raise KeyError(f"Layer {l} step {t}: expert {eid} not in dump (GPU picked {gpu_ids_t})")
                Wg, Wu, Wd = ld["experts"][eid]
                act = F.silu(torch.mv(Wg, x_moe)) * torch.mv(Wu, x_moe)
                y_moe = y_moe + float(top_weights[k_idx].item()) * torch.mv(Wd, act)

            # Shared expert
            s_act = F.silu(torch.mv(ld["shared_Wg"], x_moe)) * torch.mv(ld["shared_Wu"], x_moe)
            y_moe = y_moe + ld["shared_weight"] * torch.mv(ld["shared_Wd"], s_act)
            ref_moe_outs[l][t] = y_moe

            # 6. Post-MoE HC Residual Inject
            R = R_next + ld["H_post_moe"].unsqueeze(1) * y_moe.unsqueeze(0)
            ref_layer_outs[l][t] = R

    all_pass = True
    for l in range(num_layers):
        ld = layers[l]
        ma_a, _, _, cos_a, nf_a = compute_metrics(ld["gpu_attn"], ref_attn_outs[l])
        ma_m, _, _, cos_m, nf_m = compute_metrics(ld["gpu_moe"], ref_moe_outs[l])
        ma_o, mean_o, max_ref_o, cos_o, nf_o = compute_metrics(ld["gpu_out"], ref_layer_outs[l])

        # Layered BF16 residual-chain tolerance (compound BF16 rounding across 4 deep layers)
        tol_abs = max(0.05, 0.03 * max_ref_o)
        layer_pass = (nf_a == 0 and nf_m == 0 and nf_o == 0 and
                      cos_o >= 0.9990 and ma_o <= tol_abs and
                      router_id_matches[l] == num_steps)
        all_pass = all_pass and layer_pass

        print(f"  Layer {l} ({ld['type'].upper():3s}) | Router Top-8 exact: {router_id_matches[l]}/{num_steps}")
        print(f"    Attn/Seq sub-block : max_abs={ma_a:.6f}  cos={cos_a:.7f}")
        print(f"    MoE      sub-block : max_abs={ma_m:.6f}  cos={cos_m:.7f}")
        print(f"    Layer R_out [4x{H}]: max_abs={ma_o:.6f} (tol {tol_abs:.4f})  mean_abs={mean_o:.6f}  cos={cos_o:.7f}  [{'PASS' if layer_pass else 'FAIL'}]")

    print("================================================================================")
    print(f"[5.2 PyTorch FP32 Referee] OVERALL: {'PASS' if all_pass else 'FAIL'}")
    print("================================================================================")
    return 0 if all_pass else 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <dump_dir>", file=sys.stderr)
        sys.exit(2)
    sys.exit(verify_4layer(sys.argv[1]))
