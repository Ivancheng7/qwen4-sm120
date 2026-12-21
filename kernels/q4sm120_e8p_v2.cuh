#pragma once

// =============================================================================
// .q4sm120 v2 — 2 KB SMEM E8P_G64 8-D Sign-Symmetric VQ (2.125 bpw) + WHT-64 Kernels
//
// Zero-cuBLAS, libcudart-only sm_120a implementation:
//   - Dtype ID : Q4SM120_DTYPE_E8P_G64 = 7u (2.125 bpw exact)
//   - Codebook : 256 x 8 uint8_t magnitudes in [12..127] = EXACTLY 2,048 bytes
//                Clean-room MIT derivation from {1,3,5,7}^8 lattice init +
//                deterministic CPU Lloyd-Max on |N(0, I_8)| (QuIP#-inspired;
//                reproducible bit-for-bit via `python3 scripts/gen_e8p_codebook.py --verify`).
//                (2.0 KB SMEM, zero __constant__ memory serialization,
//                carry-free 2-instruction int8x4 sign flip for __dp4a!).
//   - Payload  : data   [N, K/8]  uint16_t (low byte = abs_idx 0..255,
//                                           high byte = 8 sign bits) -> 2.000 bpw
//                scales [N, K/64] uint8_t  UE4M3 (1 per WHT-64 block) -> 0.125 bpw
//                tensor_scale     float    global FP32 multiplier
//   - Dequant  : q_j = (sign_bit_j ? -int(cb[abs_idx][j]) : +int(cb[abs_idx][j]))
//                w_j = (float(q_j) / 127.0f) * e4m3fn(scale) * tensor_scale
//   - Codebook SHA-256: e5eeb02907db1c7aa13dd19efb0e391cb3c7bff59ccfa744a05611cbc998a1bf
// =============================================================================

#include "q4sm120_hadamard_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace qwen4::e8p_v2 {

static constexpr uint32_t Q4SM120_DTYPE_E8P_G64 = 7u;
static constexpr uint32_t E8P_V2_NUM_ENTRIES    = 256u;
static constexpr uint32_t E8P_V2_VEC_DIM        = 8u;
static constexpr uint32_t E8P_V2_GROUP_SIZE     = 64u;
static constexpr uint32_t E8P_V2_CODEBOOK_BYTES = 2048u;
static constexpr float    E8P_V2_INV_127        = 1.0f / 127.0f;

// Exact 2,048-byte clean-room MIT E8P_G64 8-D VQ codebook (256 x uint2 = 256 x 8 uint8 in [12..127])
// Generated deterministically by `python3 scripts/gen_e8p_codebook.py` (SHA-256: e5eeb02907db1c7aa13dd19efb0e391cb3c7bff59ccfa744a05611cbc998a1bf)
static constexpr uint2 kE8pV2CodebookHost[256] = {
    {0x0c0d0c0cu, 0x0d0e0c0du}, {0x0f0d0d0eu, 0x2d0d0c0eu}, {0x0f0d0d11u, 0x0e2a0d0cu}, {0x0e0e0e0eu, 0x0c0f270fu},
    {0x0d0c0e0fu, 0x0d0c0d29u}, {0x280d0f0fu, 0x0c0d0d0eu}, {0x0e280e0fu, 0x0e0e100du}, {0x0e0e290du, 0x120e0e0fu},
    {0x0f0e0d29u, 0x160e0e0fu}, {0x1110100fu, 0x2b2c100fu}, {0x0f111112u, 0x280e2a0eu}, {0x0f13110eu, 0x102d2a0eu},
    {0x0e131114u, 0x2a0f0e2au}, {0x0f111310u, 0x0e2a0f28u}, {0x0f11100fu, 0x10102b2eu}, {0x2e111011u, 0x290f1012u},
    {0x30120e0eu, 0x102b0f0eu}, {0x2c100f0eu, 0x0e0f2d10u}, {0x2c110e11u, 0x0e0f102eu}, {0x0e320f10u, 0x2e101010u},
    {0x102f100fu, 0x102c0f10u}, {0x0f32110fu, 0x0e10300fu}, {0x102f1010u, 0x100f0f2eu}, {0x2f2f100fu, 0x110e0f11u},
    {0x100f2e11u, 0x330f0f10u}, {0x0f0f3110u, 0x0f31110eu}, {0x0e11300fu, 0x0f112f0eu}, {0x1210310fu, 0x0f100f30u},
    {0x31102f0eu, 0x0e10100fu}, {0x102e2f10u, 0x10101010u}, {0x100f1030u, 0x3b11110fu}, {0x100f1033u, 0x0e2e0f10u},
    {0x1111112cu, 0x0d0f2c10u}, {0x0e101035u, 0x0e0f112eu}, {0x2e0f1031u, 0x10100f0eu}, {0x0f2e1130u, 0x0f0f100fu},
    {0x0f0f2d2cu, 0x11110f11u}, {0x0e16120fu, 0x4f11110fu}, {0x10141213u, 0x104b0f11u}, {0x0e0f1312u, 0x322f3412u},
    {0x11111213u, 0x100e4b12u}, {0x10121312u, 0x32331031u}, {0x11131512u, 0x330e312eu}, {0x10111114u, 0x0f32312fu},
    {0x0f131216u, 0x120e104du}, {0x36131515u, 0x32320e10u}, {0x33101313u, 0x3010320fu}, {0x2e12161cu, 0x0f2e2d10u},
    {0x2e0e1511u, 0x2e111235u}, {0x31111112u, 0x1233112eu}, {0x31141313u, 0x11103433u}, {0x4e131214u, 0x11101011u},
    {0x11341111u, 0x34351414u}, {0x12351312u, 0x32133512u}, {0x11391114u, 0x13353211u}, {0x0f371312u, 0x36141238u},
    {0x13381113u, 0x11351236u}, {0x12371212u, 0x12103233u}, {0x30321012u, 0x3614110eu}, {0x34371214u, 0x11341213u},
    {0x32341114u, 0x12103512u}, {0x35381310u, 0x0f131136u}, {0x13501313u, 0x12111213u}, {0x11133813u, 0x31331112u},
    {0x13123810u, 0x33123610u}, {0x0f14371au, 0x12333613u}, {0x11123814u, 0x30141134u}, {0x14133714u, 0x11351533u},
    {0x11123712u, 0x10123233u}, {0x31133712u, 0x2f131411u}, {0x33133512u, 0x13351212u}, {0x30133513u, 0x12113714u},
    {0x3a143311u, 0x12131235u}, {0x12343415u, 0x35111213u}, {0x12363411u, 0x13351212u}, {0x14363713u, 0x12153513u},
    {0x12363512u, 0x13121237u}, {0x35373512u, 0x13121314u}, {0x12134f12u, 0x12121211u}, {0x15111234u, 0x2f330f12u},
    {0x13141238u, 0x2e103010u}, {0x0f121239u, 0x11313313u}, {0x12131238u, 0x36121134u}, {0x11131334u, 0x13341136u},
    {0x12121534u, 0x14123434u}, {0x38141039u, 0x33131214u}, {0x3a121436u, 0x1238100fu}, {0x33121038u, 0x11123512u},
    {0x32111236u, 0x11121032u}, {0x12361135u, 0x33121313u}, {0x14341335u, 0x11341211u}, {0x13381437u, 0x13113612u},
    {0x13351234u, 0x13121233u}, {0x33361334u, 0x13121412u}, {0x14123337u, 0x34121313u}, {0x13133638u, 0x12351312u},
    {0x11133738u, 0x11113212u}, {0x13123735u, 0x13121237u}, {0x34133333u, 0x11131113u}, {0x11373636u, 0x12141113u},
    {0x11121350u, 0x12121411u}, {0x11111716u, 0x54351311u}, {0x12141613u, 0x34561313u}, {0x15151215u, 0x52123713u},
    {0x12131513u, 0x13543411u}, {0x11131117u, 0x35135411u}, {0x17151411u, 0x112f5113u}, {0x13131315u, 0x50121032u},
    {0x13151413u, 0x13550f3bu}, {0x13171114u, 0x3432353bu}, {0x12141516u, 0x1313573cu}, {0x12131515u, 0x3a111459u},
    {0x14121411u, 0x102b134du}, {0x12151513u, 0x12123657u}, {0x30111614u, 0x4e121112u}, {0x34151412u, 0x10571312u},
    {0x32171512u, 0x33333312u}, {0x40171617u, 0x11155a13u}, {0x38151314u, 0x393a1237u}, {0x3c141515u, 0x3c153638u},
    {0x38181414u, 0x11393737u}, {0x30131516u, 0x1311115eu}, {0x5a161613u, 0x3a111218u}, {0x5c171412u, 0x12391218u},
    {0x52141412u, 0x13163316u}, {0x57141215u, 0x14151239u}, {0x153d1617u, 0x63161616u}, {0x18401517u, 0x16621617u},
    {0x1b4e1418u, 0x47393e18u}, {0x17401616u, 0x15145e18u}, {0x174b1719u, 0x3b3f1540u}, {0x18451317u, 0x3c133c3du},
    {0x133c1513u, 0x1438433au}, {0x17401817u, 0x16171764u}, {0x3d411416u, 0x3d481516u}, {0x3f411415u, 0x39133614u},
    {0x3d431314u, 0x15393e15u}, {0x33351417u, 0x31141331u}, {0x414e1817u, 0x183b173fu}, {0x40451817u, 0x14153c3bu},
    {0x5e3e1616u, 0x15171515u}, {0x18601817u, 0x3f161416u}, {0x15621617u, 0x183c1514u}, {0x17651a16u, 0x17163d16u},
    {0x14631818u, 0x16161840u}, {0x3e641717u, 0x17161618u}, {0x16153e17u, 0x60141517u}, {0x17183f18u, 0x17661815u},
    {0x13154415u, 0x3e403915u}, {0x15184018u, 0x16146016u}, {0x16154616u, 0x39431641u}, {0x16143c14u, 0x3b133b3bu},
    {0x16134117u, 0x153b463eu}, {0x17153f15u, 0x17181662u}, {0x3d154b14u, 0x453a1516u}, {0x42184b17u, 0x3d164118u},
    {0x36154213u, 0x153c3b12u}, {0x39143e13u, 0x3f13153cu}, {0x45154617u, 0x163c153du}, {0x3b144717u, 0x14143d3eu},
    {0x63164217u, 0x16181715u}, {0x153e3b14u, 0x443c1515u}, {0x15484015u, 0x3f143c15u}, {0x16423c15u, 0x17484018u},
    {0x163f4018u, 0x43161841u}, {0x153d3f16u, 0x15411440u}, {0x163f4014u, 0x16174241u}, {0x433c3c14u, 0x45151514u},
    {0x43414215u, 0x18401517u}, {0x47413d15u, 0x16174214u}, {0x40424916u, 0x17151545u}, {0x17644117u, 0x17181517u},
    {0x17176518u, 0x41151715u}, {0x15176215u, 0x163d1517u}, {0x17196717u, 0x15174016u}, {0x16176517u, 0x1717163eu},
    {0x3c176016u, 0x14161516u}, {0x173e6116u, 0x18171516u}, {0x1916173fu, 0x65171617u}, {0x1415173bu, 0x13601717u},
    {0x13171638u, 0x3b363716u}, {0x1514143eu, 0x16155a15u}, {0x15131345u, 0x3a41173fu}, {0x14161546u, 0x3f143a37u},
    {0x17141344u, 0x14384141u}, {0x17181842u, 0x16171765u}, {0x3d171d53u, 0x40401a19u}, {0x3f161440u, 0x3c163d15u},
    {0x2f18133eu, 0x18473b14u}, {0x3913183fu, 0x3b151742u}, {0x3b19173du, 0x13391333u}, {0x42141442u, 0x15153b3du},
    {0x6017183fu, 0x15161714u}, {0x1538153cu, 0x3e3f1512u}, {0x17441642u, 0x46153f17u}, {0x13411540u, 0x183b4515u},
    {0x153f1643u, 0x3f1b1542u}, {0x16431445u, 0x16451838u}, {0x1642153du, 0x14154042u}, {0x46411741u, 0x44171618u},
    {0x41451544u, 0x193a1514u}, {0x403f1847u, 0x18164817u}, {0x3e3c1741u, 0x15141640u}, {0x18641740u, 0x19171619u},
    {0x1413413fu, 0x40401517u}, {0x15163a3au, 0x41154516u}, {0x17183e4au, 0x17404316u}, {0x1816483eu, 0x44161946u},
    {0x16184144u, 0x1542163fu}, {0x17194344u, 0x15144440u}, {0x42143d3du, 0x3b131415u}, {0x3f184e40u, 0x173c1814u},
    {0x3f153a3cu, 0x14153e13u}, {0x3a154442u, 0x1415183fu}, {0x153d3f46u, 0x43181516u}, {0x16423d3du, 0x13441616u},
    {0x18454c3du, 0x19173d18u}, {0x143f3d3du, 0x1616163fu}, {0x40414141u, 0x17141615u}, {0x1616603fu, 0x19171816u},
    {0x17191764u, 0x3f161517u}, {0x14171664u, 0x16401616u}, {0x17181969u, 0x18174118u}, {0x16171662u, 0x1717153du},
    {0x3c161763u, 0x14161617u}, {0x173e1561u, 0x17161715u}, {0x16173f64u, 0x17171718u}, {0x1916241du, 0x6c2a4614u},
    {0x171b1618u, 0x435c3e18u}, {0x18222318u, 0x36375f12u}, {0x151d1e17u, 0x5e39183cu}, {0x14191726u, 0x406f1732u},
    {0x141a1918u, 0x6b14313fu}, {0x141c1c16u, 0x15643238u}, {0x161b1a1bu, 0x431a6435u}, {0x191a181eu, 0x1550661fu},
    {0x12191517u, 0x313d1361u}, {0x1c1c1b23u, 0x33174769u}, {0x181c1c1au, 0x1344316au}, {0x3418141bu, 0x643e1715u},
    {0x3e131a1eu, 0x34631613u}, {0x48181c19u, 0x63142c14u}, {0x3f151711u, 0x1a574615u}, {0x40191a14u, 0x3c175c15u},
    {0x1a1b181eu, 0x17187f17u}, {0x3f221615u, 0x62151139u}, {0x47201d1bu, 0x16661839u}, {0x3c1e2d22u, 0x3f3e3c3du},
    {0x3e1a1d18u, 0x161d6243u}, {0x3b291b19u, 0x401c1667u}, {0x3b161823u, 0x153c125au}, {0x481c1813u, 0x1617315du},
    {0x63181c1eu, 0x3b3c1b17u}, {0x7c1f1816u, 0x2114361bu}, {0x5c171b2fu, 0x143c3c19u}, {0x70222528u, 0x271d1947u},
};

inline uint64_t e8p_g64_data_bytes(uint64_t rows, uint64_t K)  { return rows * (K / 4ULL); }
inline uint64_t e8p_g64_scale_bytes(uint64_t rows, uint64_t K) { return rows * (K / 64ULL); }

// 1. Exact dequantization of E8P_G64 [rows, K] -> FP32 [rows, K] (WHT-rotated weight space)
void dequant_e8p_g64_to_f32(
    const uint16_t* data,
    const uint8_t* scales_ue4m3,
    float tensor_scale,
    float* out_f32,
    int rows,
    int K,
    cudaStream_t stream = 0);

// 2. Single-matrix Decode GEMV with inline register WHT-64 + 2 KB SMEM E8P + __dp4a
//    x_f32 [K] (unrotated), W_e8p [N, K] (WHT-64 rotated), out_f32 [N]
void gemv_e8p_g64_wht64_decode(
    const float* x_f32,
    const uint16_t* w_data,
    const uint8_t* w_scales,
    float tensor_scale,
    float* y_f32,
    int N,
    int K,
    cudaStream_t stream = 0);

// 3. Fused 2-Launch 8-Expert MoE Decode (E=256, top_k=8, H=2048, Im=512):
//    Launch 1: Inline WHT-64 on x + Gate & Up E8P_G64 + SiLU -> mid [top_k, Im]
//    Launch 2: Inline WHT-64 on mid[0..7] + Down E8P_G64 + weighted reduce -> out [H]
void moe_e8p_g64_8exp_decode(
    const float* x_f32,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint16_t* gate_data,
    const uint8_t* gate_scales,
    float gate_tscale,
    const uint16_t* up_data,
    const uint8_t* up_scales,
    float up_tscale,
    const uint16_t* down_data,
    const uint8_t* down_scales,
    float down_tscale,
    float* mid_buf,   // scratch [top_k, Im] FP32 (16 KiB)
    float* out_f32,   // [H] FP32
    int H,
    int Im,
    int top_k,
    cudaStream_t stream = 0);

// 4. Tensor Core (mma.sync.m16n8k16 BF16) Prefill GEMM for E8P_G64:
//    Applies inline WHT-64 to X [M, K] -> BF16, dequants E8P_G64 [N, K] via 2 KB SMEM
//    into BF16 scratch tile -> executes zero-cuBLAS mma.sync.m16n8k16 -> out_f32 [M, N]
void gemm_e8p_g64_wht64_prefill_tc(
    const float* x_f32,
    const uint16_t* w_data,
    const uint8_t* w_scales,
    float tensor_scale,
    __nv_bfloat16* scratch_x_bf16,  // [M_pad, K]
    __nv_bfloat16* scratch_w_bf16,  // [N_pad, K]
    float* out_f32,                 // [M, N]
    int M,
    int N,
    int K,
    cudaStream_t stream = 0);

// 5. Reference HQ2_G32 (2.50 bpw) Fused 2-Launch 8-Expert MoE Decode for exact apples-to-apples
//    Cold-L2 speed comparison on RTX 5060 Ti (identical WHT-64 + __dp4a pipeline!)
void moe_hq2_g32_8exp_decode_ref(
    const float* x_f32,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* gate_data,
    const uint16_t* gate_scales_fp16,
    const uint8_t* up_data,
    const uint16_t* up_scales_fp16,
    const uint8_t* down_data,
    const uint16_t* down_scales_fp16,
    float* mid_buf,
    float* out_f32,
    int H,
    int Im,
    int top_k,
    cudaStream_t stream = 0);

// 6. Single-source-of-truth device pointer to kE8pV2CodebookDev[256] (2,048 B)
//    for cross-TU reuse (FP8 QMMA.SF prefill & T=3 verify) with zero -rdc=true.
const uint2* get_e8p_codebook_device_ptr();

// 7. Production T=1 BF16 Turbo E8P_G64 MoE Gate+Up+SiLU + Fused WHT-64 -> 8-Strided Q8_1 Epilogue
//    Writes exact 5,120 B StridedQ8_32 layout directly consumable by BOTH Opt-2 HQ3_G32 Down
//    (moe_turbo_hq_down_from_q8_hc) AND E8P_G64 Down (moe_e8p_g64_down_from_q8_hc)!
void moe_e8p_g64_gate_up_wht_q8(
    const __nv_bfloat16* x,                     // [H] BF16 (unrotated; WHT-64 fused!)
    const int* expert_ids,                      // [top_k]
    const qwen4::q4sm::HqExpertWeights& gate_w,
    const qwen4::q4sm::HqExpertWeights& up_w,
    void* inter_q8_out,                         // [top_k * (I/32) * 40 B] StridedQ8_32
    int top_k,
    int H,
    int I,
    cudaStream_t stream = 0);

// 8. Production T=1 Turbo E8P_G64 MoE Down + Weighted Reduce + Shared + Fused Post-MoE HC Inject
void moe_e8p_g64_down_from_q8_hc(
    const void* inter_q8_in,                    // [top_k * (I/32) * 40 B] StridedQ8_32
    const int* expert_ids,                      // [top_k]
    const float* expert_weights,                // [top_k]
    const qwen4::q4sm::HqExpertWeights& down_w,
    const __nv_bfloat16* shared_down_in,        // optional [H] BF16
    const float* shared_weight,                 // optional [1] FP32
    __nv_bfloat16* y_out,                       // optional [H] BF16
    int top_k,
    int H,
    int I,
    cudaStream_t stream = 0,
    __nv_bfloat16* R_hc_inout = nullptr,        // optional [4, H] BF16 fused HC inject
    const float* hc_inject_4 = nullptr);        // optional [4] FP32

}  // namespace qwen4::e8p_v2
