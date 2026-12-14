#include <metal_stdlib>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/linear.h"

using namespace metal;

// Path 6 pre-pass: Per-row power-of-two exponent pre-scale (bfloat -> half).
// Computes s_i = 2^(e_i) so max_k |X[i, k]| * 2^(-e_i) sits in [16, 32), preserving
// all 7 BF16 mantissa bits with zero rounding error and zero NaN/Inf on |x| = 1e5..1e35.
//
// Dispatch:
//   threadgroupsPerGrid   = (M, 1, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void act_prescale_half(
    device const bfloat* X         [[buffer(0)]],
    device half* X_half            [[buffer(1)]],
    device float* row_scales       [[buffer(2)]],
    constant GrainActPrepParams& p [[buffer(3)]],
    uint tgid_x                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    const uint row = tgid_x;
    if (row >= p.M) {
        return;
    }

    const ulong in_row = grain_offset_2d(row, p.in_stride, 0u);
    const ulong out_row = grain_offset_2d(row, p.out_stride, 0u);

    // Pass 1: find row max_abs
    float local_max = 0.0f;
    for (uint k = tid; k < p.K; k += 256u) {
        const float v = fabs(float(X[in_row + k]));
        local_max = max(local_max, v);
    }

    float sg_max = simd_max(local_max);
    threadgroup float tg_max[8];
    if (lane == 0u) {
        tg_max[simd_id] = sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_max = 0.0f;
    if (simd_id == 0u) {
        float v = (lane < 8u) ? tg_max[lane] : 0.0f;
        row_max = simd_max(v);
        if (lane == 0u) {
            float row_scale = 1.0f;
            float inv_scale = 1.0f;
            grain_prescale_factors(row_max, row_scale, inv_scale);
            row_scales[row] = row_scale;
            tg_max[0] = inv_scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_scale = tg_max[0];

    // Pass 2: scale into half and zero-pad [K..out_stride)
    for (uint k = tid; k < p.K; k += 256u) {
        X_half[out_row + k] = half(float(X[in_row + k]) * inv_scale);
    }
    for (uint k = p.K + tid; k < p.out_stride; k += 256u) {
        X_half[out_row + k] = half(0.0f);
    }
}
