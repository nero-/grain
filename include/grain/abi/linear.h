#ifndef GRAIN_ABI_LINEAR_H
#define GRAIN_ABI_LINEAR_H

#include "grain/common.h"

// Shared C / C++ / MSL 4.1 #[repr(C)] parameter structs for linear,
// activation-prep, decode GEMV (qmv4), and bandwidth microbenchmark kernels.
//
// All structs carry explicit K, padded S_elems (align_up(K, 256) for 4-bit,
// align_up(K, 128) for 8-bit), and UE8M0 scale_stride = S_elems / 32.

struct GrainGemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t A_stride;       // elements (>= K; align_up(K, 256) for 4b, align_up(K, 128) for 8b)
    uint32_t B_stride;       // S_elems (>= K; align_up(K, 256) for 4b, align_up(K, 128) for 8b)
    uint32_t C_stride;       // elements (>= N)
    uint32_t A_scale_stride; // bytes (= A_stride / 32 for MX A, else 0)
    uint32_t B_scale_stride; // bytes (= B_stride / 32 for MX B, else 0)
};

struct GrainQa8Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t A_stride;   // elements (align_up(K, 128) for int8 A, or >= K for bfloat A)
    uint32_t B_stride;   // S_elems = align_up(K, 256) for int4b B
    uint32_t C_stride;   // elements (>= N)
    uint32_t group_size; // 64
    uint32_t num_groups; // K / group_size (supports any multiple of 64, e.g. K=2880 -> 45)
};

struct GrainPqa8Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t A_stride;   // align_up(K, 128) for int8 A, or >= K for bfloat A
    uint32_t B_stride;   // S_elems = align_up(K, 256) for uint4 packed B
    uint32_t C_stride;   // elements (>= N)
    uint32_t group_size; // 64 or 128 (must divide K)
    uint32_t num_groups; // K / group_size
};

struct GrainActPrepParams {
    uint32_t M;
    uint32_t K;
    uint32_t in_stride;    // elements (>= K)
    uint32_t out_stride;   // S_elems in elements (K for half, align_up(K,256) for 4b, align_up(K,128) for 8b)
    uint32_t scale_stride; // out_stride / 32 for MX, K / 64 for QA8 g64, 1 for per-row prescale
    uint32_t group_size;   // 32 (MX), 64 (QA8), or 0 (per-row)
    uint32_t _pad0;
    uint32_t _pad1;
};

struct GrainQmvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t A_stride;       // elements (>= K)
    uint32_t B_stride;       // S_elems = align_up(K, 256)
    uint32_t C_stride;       // elements (>= N)
    uint32_t B_scale_stride; // S_elems / 32 (MXFP4) or K / 64 (QA8)
    uint32_t group_size;     // 32 (MXFP4) or 64 (QA8)
};

struct GrainBandwidthParams {
    uint64_t num_vec4;        // total uint4 elements (= bytes / 16)
    uint32_t iters_per_thread;
    uint32_t _pad0;
};

#if defined(__METAL_VERSION__) || defined(__cplusplus)
static_assert(sizeof(GrainGemmParams) == 32, "GrainGemmParams must be 32 bytes");
static_assert(alignof(GrainGemmParams) == 4, "GrainGemmParams must be 4-byte aligned");
static_assert(sizeof(GrainQa8Params) == 32, "GrainQa8Params must be 32 bytes");
static_assert(alignof(GrainQa8Params) == 4, "GrainQa8Params must be 4-byte aligned");
static_assert(sizeof(GrainPqa8Params) == 32, "GrainPqa8Params must be 32 bytes");
static_assert(alignof(GrainPqa8Params) == 4, "GrainPqa8Params must be 4-byte aligned");
static_assert(sizeof(GrainActPrepParams) == 32, "GrainActPrepParams must be 32 bytes");
static_assert(alignof(GrainActPrepParams) == 4, "GrainActPrepParams must be 4-byte aligned");
static_assert(sizeof(GrainQmvParams) == 32, "GrainQmvParams must be 32 bytes");
static_assert(alignof(GrainQmvParams) == 4, "GrainQmvParams must be 4-byte aligned");
static_assert(sizeof(GrainBandwidthParams) == 16, "GrainBandwidthParams must be 16 bytes");
static_assert(alignof(GrainBandwidthParams) == 8, "GrainBandwidthParams must be 8-byte aligned");
#endif

#endif // GRAIN_ABI_LINEAR_H
