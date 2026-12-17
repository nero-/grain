#ifndef GRAIN_ABI_MOE_H
#define GRAIN_ABI_MOE_H

#include "grain/common.h"

// Shared C / C++ / MSL 4.1 #[repr(C)] parameter structs for Week 3 MoE routing,
// GPU-indexed MXFP4 / PQA8 MoE GEMMs, FC2 scatter-add, GPT-OSS clamped SwiGLU,
// block-16 NVFP4 W4A16 linear kernels, and sliding-window + attention-sink kernels.

struct GrainRouterTopkParams {
    uint32_t M;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t logits_stride;          // >= num_experts
    uint32_t softmax_before_topk;    // 0: softmax over top_k only (GPT-OSS), 1: softmax over all E then renormalize
    uint32_t normalize_weights;      // 1: normalize selected top_k weights to sum 1.0
    uint32_t has_bias;               // 1: add router_bias[e]
    uint32_t _pad0;
};

struct GrainMoeGemmParams {
    uint32_t M;                      // number of tokens (or M_expanded = M * top_k for FC2)
    uint32_t N;                      // output features per expert
    uint32_t K;                      // logical input features (e.g. 2880)
    uint32_t A_stride;               // elements (>= K; align_up(K, 128) for int8 A)
    uint32_t B_stride;               // S_elems = align_up(K, 256) (e.g. 3072 for K=2880)
    uint32_t B_scale_stride;         // bytes: S_elems / 32 (MXFP4, e.g. 96 B) or num_groups (PQA8)
    uint32_t C_stride;               // elements (>= N)
    uint32_t num_experts;            // E (e.g. 32)
    uint32_t top_k;                  // K_route (e.g. 4)
    uint32_t group_size;             // 32 (MXFP4), 64 or 128 (PQA8)
    uint32_t num_groups;             // K / group_size
    uint32_t has_bias;               // 1: add expert_bias[e, n] (BF16)
};

struct GrainFc2ScatterParams {
    uint32_t M;                      // tokens
    uint32_t H;                      // hidden dim
    uint32_t top_k;                  // experts per token
    uint32_t in_stride;              // >= H (stride per (m, k) row in fc2_out)
    uint32_t out_stride;             // >= H (stride per token m in out)
    uint32_t has_bias;               // 1: add expert_bias[expert_id, h]
    uint32_t _pad0;
    uint32_t _pad1;
};

struct GrainGptOssSwigluParams {
    uint32_t M;                      // rows (e.g. M * top_k)
    uint32_t I;                      // intermediate dim
    uint32_t gate_stride;            // >= I (or 2*I when interleaved)
    uint32_t up_stride;              // >= I
    uint32_t out_stride;             // >= I
    uint32_t interleaved;            // 0: separate gate/up buffers, 1: interleaved [g0,u0,g1,u1,...] in gate_buf
    float    alpha;                  // 1.702f
    float    limit;                  // 7.0f
};

struct GrainNvfp4Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;                      // multiple of 32
    uint32_t A_stride;               // >= K (bfloat)
    uint32_t B_stride;               // S_elems = align_up(K, 256)
    uint32_t B_scale_stride;         // S_elems / 16 (E4M3 scale bytes per row)
    uint32_t C_stride;               // >= N
    float    global_scale;           // FP32 weight_scale_2 (default 1.0f)
};

struct GrainSlidingSinkAttnParams {
    uint32_t M;                      // query tokens (for extend) or B (for decode)
    uint32_t B;                      // batch size
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;               // supports D=64 (GPT-OSS), D=128 (Qwen3), D=256 (Qwen4)
    uint32_t q_stride;               // elements
    uint32_t o_stride;               // elements
    uint32_t page_tokens;
    uint32_t max_pages_per_seq;
    uint32_t num_pages;
    uint32_t window_size;            // 0 = full causal, >0 = sliding window (e.g. 128)
    uint32_t has_sinks;              // 1 = add learned sinks[hq] (FP32) to softmax denominator
    float    sm_scale;               // 1 / sqrt(D)
    float    k_scale;                // 1.0f
    float    v_scale;                // 1.0f
    uint32_t _pad0;
};

// Sorted Expert-Grouped NAX NVFP4 & MXFP8 MoE Prefill (Wave 2A).
// Shared across moe_sort_tokens_by_expert, moe_nvfp4_w4a16_grouped_nax_bf16,
// moe_nvfp4_w4a16_grouped_nax_w13_swiglu_bf16, moe_mxfp8_w8a16_grouped_nax_bf16,
// and moe_weighted_scatter_reduce_bf16.
struct GrainMoeGroupedNaxParams {
    uint32_t M;                  // input tokens (up to 2048)
    uint32_t N;                  // output features per expert (2*I for fused w13; H for w2/scatter)
    uint32_t K;                  // input features per expert (multiple of 32)
    uint32_t num_experts;        // E (up to 512)
    uint32_t top_k;              // active experts per token (up to 8)
    uint32_t tile_m;             // M_tile for expert grouping (32 or 64)
    uint32_t max_tiles;          // capacity of tile_* descriptor arrays
    uint32_t a_stride;           // elements per row in A (>= K; or input stride for scatter)
    uint32_t b_stride;           // S_elems (align_up(K, 256) for NVFP4, align_up(K, 128) for MXFP8)
    uint32_t b_scale_stride;     // scale bytes per row (b_stride / 16 NVFP4, b_stride / 32 MXFP8)
    uint32_t c_stride;           // elements per row in C (>= N; >= N/2 for fused w13; >= H for scatter)
    uint32_t a_indexed_by_token; // 1 = A row is slot / top_k (w13); 0 = A row is slot (w2)
    uint32_t s2_per_half;        // 0 = W_s2[e], 1 = W_s2[2*e + (n & 1)] (interleaved gate/up), 2 = W_s2[2*e + (n >= N/2)]
    uint32_t act_mode;           // GEMM: 0=none, 1=interleaved SwiGLU, 2=interleaved SiTU(softcap); scatter: 0=weighted, 1=unweighted
    float    gate_softcap;       // > 0 applies gate_softcap * tanh(g / gate_softcap) (Inkling-2 SiTU)
    float    up_softcap;         // > 0 applies up_softcap * tanh(u / up_softcap) (Inkling-2 SiTU)
};

#if defined(__METAL_VERSION__) || defined(__cplusplus)
static_assert(sizeof(GrainRouterTopkParams) == 32, "GrainRouterTopkParams must be 32 bytes");
static_assert(alignof(GrainRouterTopkParams) == 4, "GrainRouterTopkParams must be 4-byte aligned");
static_assert(sizeof(GrainMoeGemmParams) == 48, "GrainMoeGemmParams must be 48 bytes");
static_assert(alignof(GrainMoeGemmParams) == 4, "GrainMoeGemmParams must be 4-byte aligned");
static_assert(sizeof(GrainFc2ScatterParams) == 32, "GrainFc2ScatterParams must be 32 bytes");
static_assert(alignof(GrainFc2ScatterParams) == 4, "GrainFc2ScatterParams must be 4-byte aligned");
static_assert(sizeof(GrainGptOssSwigluParams) == 32, "GrainGptOssSwigluParams must be 32 bytes");
static_assert(alignof(GrainGptOssSwigluParams) == 4, "GrainGptOssSwigluParams must be 4-byte aligned");
static_assert(sizeof(GrainNvfp4Params) == 32, "GrainNvfp4Params must be 32 bytes");
static_assert(alignof(GrainNvfp4Params) == 4, "GrainNvfp4Params must be 4-byte aligned");
static_assert(sizeof(GrainSlidingSinkAttnParams) == 64, "GrainSlidingSinkAttnParams must be 64 bytes");
static_assert(alignof(GrainSlidingSinkAttnParams) == 4, "GrainSlidingSinkAttnParams must be 4-byte aligned");
static_assert(sizeof(GrainMoeGroupedNaxParams) == 64, "GrainMoeGroupedNaxParams must be 64 bytes");
static_assert(alignof(GrainMoeGroupedNaxParams) == 4, "GrainMoeGroupedNaxParams must be 4-byte aligned");
#endif

#endif // GRAIN_ABI_MOE_H
