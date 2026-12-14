#ifndef GRAIN_ABI_NORM_ROPE_H
#define GRAIN_ABI_NORM_ROPE_H

#include "grain/common.h"

// Shared C / C++ / MSL 4.1 #[repr(C)] parameter structs for RMSNorm,
// fused residual+RMSNorm, fused Q/K RMSNorm+NeoX RoPE, and SwiGLU kernels.

struct GrainRmsNormParams {
    uint32_t M;          // number of rows (tokens)
    uint32_t H;          // hidden dimension (arbitrary, including non-power-of-2)
    uint32_t in_stride;  // input row stride in elements (>= H)
    uint32_t out_stride; // output row stride in elements (>= H)
    uint32_t res_stride; // residual row stride in elements (>= H for residual_rmsnorm, else 0)
    float    eps;        // RMSNorm epsilon (e.g. 1e-6f)
    uint32_t _pad0;
    uint32_t _pad1;
};

struct GrainQkNormRopeParams {
    uint32_t M;            // number of tokens
    uint32_t num_q_heads;  // number of query heads (e.g. 32)
    uint32_t num_kv_heads; // number of key/value heads (e.g. 8)
    uint32_t head_dim;     // head dimension D (even, e.g. 128)
    uint32_t q_stride;     // Q row stride in elements (>= num_q_heads * head_dim)
    uint32_t k_stride;     // K row stride in elements (>= num_kv_heads * head_dim)
    float    eps;          // Q/K per-head RMSNorm epsilon
    float    rope_theta;   // NeoX RoPE theta base (e.g. 1000000.0f)
    uint32_t rotary_dim;   // rotary dims (even, <= head_dim; 0 means full head_dim)
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

// SwiGLU layout modes (`GrainSwigluParams::layout`):
//   0 = split buffers: gate[M, gate_stride] and up[M, up_stride]
//   1 = concatenated [M, 2*I]: gate in [0..I), up in [I..2*I) inside gate buffer
//   2 = pair-interleaved [M, 2*I]: gate at 2*i, up at 2*i+1 inside gate buffer
struct GrainSwigluParams {
    uint32_t M;           // number of rows (tokens)
    uint32_t I;           // intermediate dimension (e.g. 9728)
    uint32_t gate_stride; // elements (>= I for layout 0, >= 2*I for layout 1/2)
    uint32_t up_stride;   // elements (>= I for layout 0, ignored for layout 1/2)
    uint32_t out_stride;  // elements (>= I)
    uint32_t layout;      // 0 = split, 1 = concat [gate|up], 2 = pair-interleaved [g0,u0,...]
    uint32_t _pad0;
    uint32_t _pad1;
};

#if defined(__METAL_VERSION__) || defined(__cplusplus)
static_assert(sizeof(GrainRmsNormParams) == 32, "GrainRmsNormParams must be 32 bytes");
static_assert(alignof(GrainRmsNormParams) == 4, "GrainRmsNormParams must be 4-byte aligned");
static_assert(sizeof(GrainQkNormRopeParams) == 48, "GrainQkNormRopeParams must be 48 bytes");
static_assert(alignof(GrainQkNormRopeParams) == 4, "GrainQkNormRopeParams must be 4-byte aligned");
static_assert(sizeof(GrainSwigluParams) == 32, "GrainSwigluParams must be 32 bytes");
static_assert(alignof(GrainSwigluParams) == 4, "GrainSwigluParams must be 4-byte aligned");
#endif

#endif // GRAIN_ABI_NORM_ROPE_H
