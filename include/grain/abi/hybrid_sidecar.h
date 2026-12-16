#ifndef GRAIN_ABI_HYBRID_SIDECAR_H
#define GRAIN_ABI_HYBRID_SIDECAR_H

#include "grain/common.h"

// Shared C / C++ / MSL 4.1 #[repr(C)] parameter structs for Week 4 hybrid
// architecture kernels (FP32 GDN recurrence, QSA D=256 sparse paged attention
// with fused output sigmoid gate, 4-stream Hyper-Connections mixer, BF16/MXFP4
// PLE gather) and jmni-cortex / WARMIND DUO runtime steering sidecar kernels
// (standalone subspace_steer_bf16 and fused subspace_steer_residual_rmsnorm_bf16).

struct GrainGdnStepParams {
    uint32_t B;                 // batch size (decode) or seq chunk M (prefill)
    uint32_t num_heads;         // H_gdn
    uint32_t head_k_dim;        // d_k (e.g. 128)
    uint32_t head_v_dim;        // d_v (e.g. 128)
    uint32_t qkv_stride;        // elements per row in Q, K, V
    uint32_t out_stride;        // elements per row in Y
    uint32_t state_row_stride;  // floats per ContinuationPool slot (0 = packed num_heads*d_k*d_v)
    uint32_t state_offset_f32;  // float offset inside slot for this layer's S_t
    uint32_t num_state_rows;    // total rows in ContinuationPool (row 0 = immutable null row!)
    uint32_t is_prefill;        // 0 = batched decode (B slots, 1 tok/slot), 1 = sequential chunk M on slot 0
    uint32_t _pad0;
    uint32_t _pad1;
};

struct GrainQsaAttnParams {
    uint32_t M;                 // query tokens (extend) or B (decode)
    uint32_t B;                 // batch size
    uint32_t num_q_heads;       // e.g. 16
    uint32_t num_kv_heads;      // e.g. 2
    uint32_t head_dim;          // 256 (also supports 128)
    uint32_t q_stride;
    uint32_t o_stride;
    uint32_t page_tokens;
    uint32_t max_pages_per_seq;
    uint32_t num_pages;
    uint32_t top_k_pages;       // 0 = attend all seq_len pages, >0 = attend strictly selected_pages[b, 0..top_k_pages)
    uint32_t has_output_gate;   // 1 = multiply O by sigmoid(gate_in) fused (#206)
    float    sm_scale;          // 1 / sqrt(head_dim)
    float    k_scale;           // 1.0f
    float    v_scale;           // 1.0f
    uint32_t _pad0;
};

struct GrainHcMixParams {
    uint32_t M;                 // tokens
    uint32_t H;                 // hidden_size (e.g. 2048)
    uint32_t num_streams;       // 4
    uint32_t stream_stride;     // >= H
    uint32_t out_stride;        // >= H
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

struct GrainPleGatherParams {
    uint32_t M;                 // tokens
    uint32_t H;                 // hidden_size
    uint32_t vocab_size;        // PLE table rows
    uint32_t table_stride;      // elements (>= H; align_up(H, 256) for mxfp4)
    uint32_t scale_stride;      // bytes (table_stride / 32 for mxfp4, else 0)
    uint32_t out_stride;        // >= H
    float    scale;             // scalar multiplier (default 1.0f)
    uint32_t add_to_out;        // 1 = out += gathered, 0 = out = gathered
};

struct GrainSubspaceSteerParams {
    uint32_t M;                 // tokens / batch rows
    uint32_t H;                 // hidden_size (output/write dim)
    uint32_t D_read;            // read_basis dim (== H for symmetric qwen_rank2 / deepseek_rank1)
    uint32_t rank;              // 1, 2, or 3
    uint32_t in_stride;         // >= H
    uint32_t out_stride;        // >= H
    uint32_t read_stride;       // >= D_read (unused if has_read_basis == 0)
    uint32_t has_read_basis;    // 1 = oblique v2 (dot on read_in * read_basis)
    uint32_t has_row_gain;      // 1 = deepseek_rank1 post-multiply (1 + s * (gain[h] - 1))
    uint32_t per_rank_strength; // 0 = scalar strength[0] (UNCAPPED >= 0), 1 = vector strength[rank]
    float    rms_eps;           // used by fused subspace_steer_residual_rmsnorm_bf16 (else 0)
    uint32_t res_stride;        // residual stream stride for fused variant
};

#if defined(__METAL_VERSION__) || defined(__cplusplus)
static_assert(sizeof(GrainGdnStepParams) == 48, "GrainGdnStepParams must be 48 bytes");
static_assert(alignof(GrainGdnStepParams) == 4, "GrainGdnStepParams must be 4-byte aligned");
static_assert(sizeof(GrainQsaAttnParams) == 64, "GrainQsaAttnParams must be 64 bytes");
static_assert(alignof(GrainQsaAttnParams) == 4, "GrainQsaAttnParams must be 4-byte aligned");
static_assert(sizeof(GrainHcMixParams) == 32, "GrainHcMixParams must be 32 bytes");
static_assert(alignof(GrainHcMixParams) == 4, "GrainHcMixParams must be 4-byte aligned");
static_assert(sizeof(GrainPleGatherParams) == 32, "GrainPleGatherParams must be 32 bytes");
static_assert(alignof(GrainPleGatherParams) == 4, "GrainPleGatherParams must be 4-byte aligned");
static_assert(sizeof(GrainSubspaceSteerParams) == 48, "GrainSubspaceSteerParams must be 48 bytes");
static_assert(alignof(GrainSubspaceSteerParams) == 4, "GrainSubspaceSteerParams must be 4-byte aligned");
#endif

#endif // GRAIN_ABI_HYBRID_SIDECAR_H
