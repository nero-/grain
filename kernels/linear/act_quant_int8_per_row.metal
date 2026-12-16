#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/linear.h"

using namespace metal;

// Symmetric per-row bfloat -> int8_t activation quantizer for W8A8 INT8 and PQA8 long-K W4A8.
// Emits:
//   - X_q[M, out_stride]  (int8_t, out_stride = align_up(K, 128), zero-padded [K..out_stride))
//   - X_scale[M]          (float: (amax > 0) ? (amax / 127.0f) : 1.0f)
//
// Dispatch:
//   threadgroupsPerGrid   = (M, 1, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void act_quant_int8_per_row(
    device const bfloat* X         [[buffer(0)]],
    device int8_t* X_q             [[buffer(1)]],
    device float* X_scale          [[buffer(2)]],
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
    const bool vec4_ok = ((p.K & 3u) == 0u) && ((p.in_stride & 3u) == 0u) && ((p.out_stride & 3u) == 0u);

    // Pass 1: compute row amax in FP32 (handles |x| = 1e5..1e35 BF16 outliers cleanly)
    float local_max = 0.0f;
    if (vec4_ok) {
        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(X + in_row);
        const uint k4_end = p.K >> 2u;
        for (uint k4 = tid; k4 < k4_end; k4 += 256u) {
            const float4 v = fabs(float4(x4[k4]));
            local_max = max(local_max, max(max(v.x, v.y), max(v.z, v.w)));
        }
    } else {
        for (uint k = tid; k < p.K; k += 256u) {
            local_max = max(local_max, fabs(float(X[in_row + k])));
        }
    }

    const float sg_max = simd_max(local_max);
    threadgroup float tg_max[8];
    if (lane == 0u) {
        tg_max[simd_id] = sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float v = (lane < 8u) ? tg_max[lane] : 0.0f;
        const float row_max = simd_max(v);
        if (lane == 0u) {
            const bool valid_pos = (row_max > 0.0f) && isfinite(row_max);
            const float scale = valid_pos ? (row_max / 127.0f) : 1.0f;
            const float inv_scale = valid_pos ? (127.0f / row_max) : 0.0f;
            X_scale[row] = scale;
            tg_max[0] = inv_scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_scale = tg_max[0];

    // Pass 2: symmetric quantize [0..K) and zero-pad [K..out_stride)
    if (vec4_ok) {
        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(X + in_row);
        device char4* q4 = reinterpret_cast<device char4*>(X_q + out_row);
        const uint k4_end = p.K >> 2u;
        const uint out4_end = p.out_stride >> 2u;
        for (uint k4 = tid; k4 < k4_end; k4 += 256u) {
            const float4 v = clamp(rint(float4(x4[k4]) * inv_scale), -127.0f, 127.0f);
            q4[k4] = char4(int4(v));
        }
        for (uint k4 = k4_end + tid; k4 < out4_end; k4 += 256u) {
            q4[k4] = char4(0);
        }
    } else {
        for (uint k = tid; k < p.K; k += 256u) {
            const float qf = clamp(rint(float(X[in_row + k]) * inv_scale), -127.0f, 127.0f);
            X_q[out_row + k] = int8_t(int(qf));
        }
        for (uint k = p.K + tid; k < p.out_stride; k += 256u) {
            X_q[out_row + k] = int8_t(0);
        }
    }
}
