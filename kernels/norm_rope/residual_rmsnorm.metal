#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/norm_rope.h"

using namespace metal;

// Fused Residual-Add + RMSNorm:
//   h[m, i] = bfloat(float(h[m, i]) + float(x[m, i]))
//   y[m, i] = bfloat(float(h[m, i]) * rsqrt(mean(h[m]^2) + eps) * weight[i])
// Writes both updated residual `h` and normalized `y` with FP32 variance & gains.
//
// Dispatch:
//   threadgroupsPerGrid   = (M, 1, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void residual_rmsnorm_bf16(
    device bfloat* h                [[buffer(0)]],
    device const bfloat* x          [[buffer(1)]],
    device const float* weight      [[buffer(2)]],
    device bfloat* y                [[buffer(3)]],
    constant GrainRmsNormParams& p  [[buffer(4)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    if (tgid >= p.M || p.H == 0u) {
        return;
    }

    const uint r_stride = (p.res_stride > 0u) ? p.res_stride : p.in_stride;
    const ulong h_base = grain_offset_2d(tgid, r_stride, 0u);
    const ulong x_base = grain_offset_2d(tgid, p.in_stride, 0u);
    const ulong y_base = grain_offset_2d(tgid, p.out_stride, 0u);
    const uint H = p.H;
    const uint vec_H = H & ~3u;

    float partial = 0.0f;
    if (((h_base & 3ull) == 0ull) && ((x_base & 3ull) == 0ull) && vec_H > 0u) {
        device bfloat4* h4 = reinterpret_cast<device bfloat4*>(h + h_base);
        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + x_base);
        const uint nvec = vec_H >> 2u;
        for (uint v = tid; v < nvec; v += 256u) {
            const bfloat4 sum_bf = bfloat4(float4(h4[v]) + float4(x4[v]));
            h4[v] = sum_bf;
            const float4 hf = float4(sum_bf);
            partial = fma(hf.x, hf.x, partial);
            partial = fma(hf.y, hf.y, partial);
            partial = fma(hf.z, hf.z, partial);
            partial = fma(hf.w, hf.w, partial);
        }
        for (uint i = vec_H + tid; i < H; i += 256u) {
            const bfloat sum_bf = bfloat(float(h[h_base + i]) + float(x[x_base + i]));
            h[h_base + i] = sum_bf;
            const float hf = float(sum_bf);
            partial = fma(hf, hf, partial);
        }
    } else {
        for (uint i = tid; i < H; i += 256u) {
            const bfloat sum_bf = bfloat(float(h[h_base + i]) + float(x[x_base + i]));
            h[h_base + i] = sum_bf;
            const float hf = float(sum_bf);
            partial = fma(hf, hf, partial);
        }
    }

    threadgroup float tg_sum[8];
    const float sg_sum = simd_sum(partial);
    if (lane == 0u) {
        tg_sum[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float v = (lane < 8u) ? tg_sum[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) {
            tg_sum[0] = 1.0f / sqrt(total / float(H) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_sum[0];

    if (((h_base & 3ull) == 0ull) && ((y_base & 3ull) == 0ull) && vec_H > 0u) {
        const device bfloat4* h4 = reinterpret_cast<device const bfloat4*>(h + h_base);
        const device float4* w4 = reinterpret_cast<device const float4*>(weight);
        device bfloat4* y4 = reinterpret_cast<device bfloat4*>(y + y_base);
        const uint nvec = vec_H >> 2u;
        for (uint v = tid; v < nvec; v += 256u) {
            const float4 hf = float4(h4[v]);
            const float4 wf = w4[v];
            y4[v] = bfloat4(hf * inv_rms * wf);
        }
        for (uint i = vec_H + tid; i < H; i += 256u) {
            y[y_base + i] = bfloat(float(h[h_base + i]) * inv_rms * weight[i]);
        }
    } else {
        for (uint i = tid; i < H; i += 256u) {
            y[y_base + i] = bfloat(float(h[h_base + i]) * inv_rms * weight[i]);
        }
    }
}
