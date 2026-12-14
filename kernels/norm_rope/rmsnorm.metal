#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/norm_rope.h"

using namespace metal;

// RMSNorm: y[m, i] = bfloat(float(x[m, i]) * rsqrt(mean(x[m]^2) + eps) * weight[i])
// BF16 I/O, FP32 sum-of-squares & FP32 gains, arbitrary H (including non-power-of-2).
//
// Dispatch:
//   threadgroupsPerGrid   = (M, 1, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void rmsnorm_bf16(
    device const bfloat* x          [[buffer(0)]],
    device const float* weight      [[buffer(1)]],
    device bfloat* y                [[buffer(2)]],
    constant GrainRmsNormParams& p  [[buffer(3)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    if (tgid >= p.M || p.H == 0u) {
        return;
    }

    const ulong x_base = grain_offset_2d(tgid, p.in_stride, 0u);
    const ulong y_base = grain_offset_2d(tgid, p.out_stride, 0u);
    const uint H = p.H;
    const uint vec_H = H & ~3u;

    float partial = 0.0f;
    if (((x_base & 3ull) == 0ull) && vec_H > 0u) {
        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + x_base);
        const uint nvec = vec_H >> 2u;
        for (uint v = tid; v < nvec; v += 256u) {
            const float4 xf = float4(x4[v]);
            partial = fma(xf.x, xf.x, partial);
            partial = fma(xf.y, xf.y, partial);
            partial = fma(xf.z, xf.z, partial);
            partial = fma(xf.w, xf.w, partial);
        }
        for (uint i = vec_H + tid; i < H; i += 256u) {
            const float xf = float(x[x_base + i]);
            partial = fma(xf, xf, partial);
        }
    } else {
        for (uint i = tid; i < H; i += 256u) {
            const float xf = float(x[x_base + i]);
            partial = fma(xf, xf, partial);
        }
    }

    threadgroup float tg_sum[8];
    const float sg_sum = simd_sum(partial);
    if (lane == 0u) {
        tg_sum[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (simd_id == 0u) {
        const float v = (lane < 8u) ? tg_sum[lane] : 0.0f;
        total = simd_sum(v);
        if (lane == 0u) {
            tg_sum[0] = 1.0f / sqrt(total / float(H) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_sum[0];

    if (((x_base & 3ull) == 0ull) && ((y_base & 3ull) == 0ull) && vec_H > 0u) {
        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + x_base);
        const device float4* w4 = reinterpret_cast<device const float4*>(weight);
        device bfloat4* y4 = reinterpret_cast<device bfloat4*>(y + y_base);
        const uint nvec = vec_H >> 2u;
        for (uint v = tid; v < nvec; v += 256u) {
            const float4 xf = float4(x4[v]);
            const float4 wf = w4[v];
            y4[v] = bfloat4(xf * inv_rms * wf);
        }
        for (uint i = vec_H + tid; i < H; i += 256u) {
            y[y_base + i] = bfloat(float(x[x_base + i]) * inv_rms * weight[i]);
        }
    } else {
        for (uint i = tid; i < H; i += 256u) {
            y[y_base + i] = bfloat(float(x[x_base + i]) * inv_rms * weight[i]);
        }
    }
}
