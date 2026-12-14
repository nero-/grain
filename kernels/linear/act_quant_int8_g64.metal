#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/linear.h"

using namespace metal;

// Path 4 pre-pass (VERDICT.md B3):
// Per-64-group symmetric bfloat -> int8_t activation quantizer.
// Emits:
//   - X_q[M, out_stride]      (int8_t, out_stride = align_up(K, 128), zero-padded [K..out_stride))
//   - X_scales[M, num_groups] (float: max_abs / 127.0f)
//   - X_sums[M, num_groups]   (float: exact sum_{j=0..63} float(X[m, 64*g + j]))
//
// Dispatch:
//   grid = (out_stride / 64, M, 1)  (each simdgroup of 32 lanes handles one 64-element group,
//                                    so 1 threadgroup of 32 threads = 1 group of 64 elements;
//                                    or 128 threads = 4 groups per TG!)
// Here we use 4 simdgroups (128 threads) per threadgroup, handling 4 groups (256 elems) per TG:
//   threadgroupsPerGrid = (div_ceil(out_stride / 64, 4), M, 1)
//   threadsPerThreadgroup = (128, 1, 1)
[[kernel]] void act_quant_int8_g64(
    device const bfloat* X        [[buffer(0)]],
    device int8_t* X_q            [[buffer(1)]],
    device float* X_scales        [[buffer(2)]],
    device float* X_sums          [[buffer(3)]],
    constant GrainActPrepParams& p [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    const uint row = tgid.y;
    const uint g = tgid.x * 4u + simd_id;
    const uint total_out_groups = p.out_stride / 64u;
    if (row >= p.M || g >= total_out_groups) {
        return;
    }

    const uint k_base = g * 64u;
    const ulong out_base = grain_offset_2d(row, p.out_stride, k_base);

    // Zero-fill padding groups beyond K (e.g. K = 2880 -> out_stride = 2944)
    if (k_base >= p.K) {
        X_q[out_base + lane * 2u] = int8_t(0);
        X_q[out_base + lane * 2u + 1u] = int8_t(0);
        return;
    }

    const ulong in_base = grain_offset_2d(row, p.in_stride, k_base);
    const uint k0 = k_base + lane * 2u;
    const uint k1 = k0 + 1u;

    const float v0 = (k0 < p.K) ? float(X[in_base + lane * 2u]) : 0.0f;
    const float v1 = (k1 < p.K) ? float(X[in_base + lane * 2u + 1u]) : 0.0f;

    const float local_max = max(fabs(v0), fabs(v1));
    const float g_max = simd_max(local_max);
    const float g_sum = simd_sum(v0 + v1);

    const float scale = (g_max > 0.0f) ? (g_max / 127.0f) : 0.0f;
    const float inv_scale = (g_max > 0.0f) ? (127.0f / g_max) : 0.0f;

    const int q0 = clamp(int(rint(v0 * inv_scale)), -127, 127);
    const int q1 = clamp(int(rint(v1 * inv_scale)), -127, 127);

    X_q[out_base + lane * 2u] = int8_t(q0);
    X_q[out_base + lane * 2u + 1u] = int8_t(q1);

    if (lane == 0u) {
        const ulong sg_off = grain_offset_2d(row, p.scale_stride, g);
        X_scales[sg_off] = scale;
        X_sums[sg_off] = g_sum;
    }
}
