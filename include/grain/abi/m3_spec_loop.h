#ifndef GRAIN_ABI_M3_SPEC_LOOP_H
#define GRAIN_ABI_M3_SPEC_LOOP_H

#include "grain/common.h"

// Shared C / C++ / MSL 4.1 #[repr(C)] parameter structs for Milestone M3 kernels:
//   - Looped-core Inkling-2-Mini (attn_res, static/dynamic sconv, middle-cycle
//     loop controller, QK L2 clip + value norm without gamma, logit softcap)
//   - SiTU NVFP4 MoE (router with learned bias, SiTU activation, grouped NVFP4
//     W4A16 decode/prefill for fused Inkling-2-Mini w13/w2 & Qwen4-35B-A3B-NVFP4)
//   - Zero-copy 10-entry rotated ring verify (#120) 3-launch batched commit
//   - DFlash2 parallel block-8 drafter (context fuse, embed_norm + mask, shortlist
//     selector with isfinite-guarded post-softcap preserving -inf)
//   - MTP (Qwen4-35B-A3B) & DSpark Markov rnn_hidden recurrence

struct GrainAttnResParams {
    uint32_t M;            // tokens
    uint32_t H;            // hidden_size
    uint32_t num_sources;  // number of prior layer/pass states (1..32)
    float    eps;          // RMSNorm epsilon (e.g. 1e-6f)
    uint32_t query_stride; // elements per token in query (>= H)
    uint32_t src_stride;   // elements per token in each source (>= H)
    uint32_t out_stride;   // elements per token in output (>= H)
    uint32_t _pad0;
};

struct GrainSconvParams {
    uint32_t B;                 // batch lanes (decode/verify) or batch sequences (prefill)
    uint32_t T;                 // tokens per lane (1..8 decode/verify, >= 1 prefill)
    uint32_t D;                 // channel dimension
    uint32_t kernel_size;       // causal depthwise conv kernel width (= 4, tail state = 3 rows)
    uint32_t is_dynamic;        // 0 = static local weight[D,4], 1 = dynamic global static_w[D,4] + dyn_w[M,D,4]
    uint32_t state_stride_rows; // D-element rows per ContinuationPool slot (>= kernel_size - 1; 0 = kernel_size - 1)
    uint32_t null_row_index;    // immutable null slot index (always 0)
    uint32_t num_state_rows;    // total slots in ContinuationPool (bounds guard)
    uint32_t in_stride;         // elements per token row in input (>= D)
    uint32_t out_stride;        // elements per token row in output (>= D)
    uint32_t _pad0;
    uint32_t _pad1;
};

struct GrainLoopControllerParams {
    uint32_t M;                  // tokens
    uint32_t H;                  // hidden_size
    uint32_t pass_idx;           // middle-cycle pass index in {0, 1, 2}
    uint32_t rank;               // low-rank down-projection dim
    float    eps;                // RMSNorm / L2 epsilon (e.g. 1e-6f)
    float    qk_clip_threshold;  // L2 norm clip threshold for Q/K (> 0 enables)
    float    rel_clip_threshold; // relative L2 clip threshold (> 0 enables)
    float    softcap;            // final logit softcapping value (e.g. 30.0f)
    uint32_t num_q_heads;        // Q head count for qk_l2_clip_value_norm_bf16
    uint32_t num_kv_heads;       // K/V head count for qk_l2_clip_value_norm_bf16
    uint32_t head_dim;           // head dim D for qk_l2_clip_value_norm_bf16
    uint32_t vocab_size;         // padded vocab size V for logit_softcap_bf16_to_f32
    uint32_t valid_vocab_size;   // valid vocab size (token_id >= valid_vocab_size -> -inf)
    uint32_t in_stride;          // input row stride (>= H or >= vocab_size)
    uint32_t out_stride;         // output row stride (>= H or >= vocab_size)
    uint32_t flags;              // bit 0: has_learned_scale for qk_l2_clip
};

struct GrainSituMoeParams {
    uint32_t M;                 // tokens
    uint32_t N;                 // output features per expert (e.g. 2*I for fused w13 or I / H)
    uint32_t K;                 // logical input features (e.g. hidden_size or intermediate_size)
    uint32_t num_experts;       // E
    uint32_t top_k;             // active experts per token
    uint32_t has_router_bias;   // 1: add gate.bias[e] to router logits
    uint32_t scale_group_size;  // 16 (NVFP4) or 32 (MXFP4)
    uint32_t k_padded;          // S_elems = align_up(K, 256)
    uint32_t a_stride;          // elements per row in A (>= K)
    uint32_t b_scale_stride;    // scale bytes per row (k_padded / scale_group_size)
    uint32_t c_stride;          // elements per row in C (>= N)
    uint32_t use_sigmoid;       // 1 = sigmoid router weights, 0 = softmax router weights
    uint32_t normalize_weights; // 1 = renormalize selected top_k weights to sum 1.0
    uint32_t has_expert_bias;   // 1 = add BF16 expert_bias[e, n]
    uint32_t fused_w13;         // 1 = fused [E, 2*I, H] split gate/up activation layout
    uint32_t _pad0;
};

struct GrainRingVerifyParams {
    uint32_t B;                // active batch lanes
    uint32_t max_draft_tokens; // K <= 8 (so up to K+1 emitted tokens per step)
    uint32_t ring_capacity;    // rotated ring capacity (default 10)
    uint32_t vocab_size;       // full padded vocab size V
    uint32_t valid_vocab_size; // valid vocab cutoff (e.g. 200058 or vocab_size)
    float    temperature;      // 0.0f = exact greedy, > 0.0f = Philox rejection + residual
    uint32_t top_k;            // 0 = disabled, > 0 = top-k target filter
    float    top_p;            // 1.0f = disabled, (0,1) = nucleus target filter
    uint32_t null_row_index;   // immutable null slot index (always 0)
    uint32_t logits_stride;    // float stride per logit row (>= vocab_size)
    uint32_t num_state_rows;   // total ContinuationPool slots (bounds guard)
    uint32_t _pad0;
};

struct GrainDflash2Params {
    uint32_t B;                        // batch lanes
    uint32_t block_size;               // draft block size (default 8)
    uint32_t H;                        // hidden_size
    uint32_t num_target_layers;        // captured target hidden layers (4 for Inkling-2-Mini, 5 for Qwen4)
    uint32_t vocab_size;               // full padded vocab size V
    uint32_t valid_vocab_size;         // valid vocab size (token_id >= valid_vocab_size -> -inf)
    uint32_t selector_rank;            // shortlist projection rank (default 256)
    uint32_t selector_top_k;           // shortlist top-k output count (default 16)
    float    final_logit_softcapping;  // softcap value (e.g. 30.0f; <= 0 disables)
    uint32_t softcap_after_correction; // 1 = apply isfinite-guarded softcap after bias/masking
    uint32_t mask_token_id;            // <|MASK|> token id for draft block slots 1..block_size-1
    float    eps;                      // RMSNorm epsilon (e.g. 1e-6f)
    uint32_t in_stride;                // input hidden stride (>= H)
    uint32_t out_stride;               // output hidden stride (>= H or >= num_target_layers*H)
    uint32_t logits_stride;            // logit row stride (>= vocab_size)
    uint32_t _pad0;
};

struct GrainMtpDsparkParams {
    uint32_t B;                       // batch lanes (or tokens for mtp_fuse_embed_hidden_bf16)
    uint32_t block_size;              // draft block size (default 8)
    uint32_t H;                       // hidden_size
    uint32_t markov_rank;             // DSpark Markov rnn_hidden dim (default 256)
    uint32_t vocab_size;              // vocab size V
    uint32_t valid_vocab_size;        // valid vocab cutoff
    float    eps;                     // RMSNorm epsilon (e.g. 1e-6f)
    float    final_logit_softcapping; // logit softcap (e.g. 30.0f; <= 0 disables)
    uint32_t in_stride;               // input row stride (>= H)
    uint32_t out_stride;              // output row stride (>= H)
    uint32_t num_state_rows;          // total ContinuationPool slots (bounds guard)
    uint32_t null_row_index;          // immutable null slot index (always 0)
};

#if defined(__METAL_VERSION__) || defined(__cplusplus)
static_assert(sizeof(GrainAttnResParams) == 32, "GrainAttnResParams must be 32 bytes");
static_assert(alignof(GrainAttnResParams) == 4, "GrainAttnResParams must be 4-byte aligned");
static_assert(sizeof(GrainSconvParams) == 48, "GrainSconvParams must be 48 bytes");
static_assert(alignof(GrainSconvParams) == 4, "GrainSconvParams must be 4-byte aligned");
static_assert(sizeof(GrainLoopControllerParams) == 64, "GrainLoopControllerParams must be 64 bytes");
static_assert(alignof(GrainLoopControllerParams) == 4, "GrainLoopControllerParams must be 4-byte aligned");
static_assert(sizeof(GrainSituMoeParams) == 64, "GrainSituMoeParams must be 64 bytes");
static_assert(alignof(GrainSituMoeParams) == 4, "GrainSituMoeParams must be 4-byte aligned");
static_assert(sizeof(GrainRingVerifyParams) == 48, "GrainRingVerifyParams must be 48 bytes");
static_assert(alignof(GrainRingVerifyParams) == 4, "GrainRingVerifyParams must be 4-byte aligned");
static_assert(sizeof(GrainDflash2Params) == 64, "GrainDflash2Params must be 64 bytes");
static_assert(alignof(GrainDflash2Params) == 4, "GrainDflash2Params must be 4-byte aligned");
static_assert(sizeof(GrainMtpDsparkParams) == 48, "GrainMtpDsparkParams must be 48 bytes");
static_assert(alignof(GrainMtpDsparkParams) == 4, "GrainMtpDsparkParams must be 4-byte aligned");
#endif

#endif // GRAIN_ABI_M3_SPEC_LOOP_H
