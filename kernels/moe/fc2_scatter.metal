#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/moe.h"

using namespace metal;

// Single-copy fused MoE FC2 weighted scatter-add (FP32 accumulation -> BF16 output).
// Computes for each token m in [0..M) and hidden channel h in [0..H):
//   out[m, h] = bfloat(sum_{k=0..top_k-1, eid >= 0} expert_weights[m, k] * (fc2_out[m*top_k + k, h] + bias[eid, h]))
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(H, 256), M, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void fc2_scatter_add_bf16(
    device const float* fc2_out            [[buffer(0)]],
    device const float* expert_weights     [[buffer(1)]],
    device const int* expert_ids           [[buffer(2)]],
    device const bfloat* bias              [[buffer(3)]],
    device bfloat* out                     [[buffer(4)]],
    constant GrainFc2ScatterParams& p      [[buffer(5)]],
    uint2 gid                              [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (m >= p.M || h >= p.H) {
        return;
    }

    float acc = 0.0f;
    const ulong meta_base = ulong(m) * ulong(p.top_k);
    for (uint k = 0u; k < p.top_k; ++k) {
        const int eid = expert_ids[meta_base + k];
        if (eid < 0) {
            continue;
        }
        const float w = expert_weights[meta_base + k];
        float v = fc2_out[grain_offset_2d(m * p.top_k + k, p.in_stride, h)];
        if (p.has_bias != 0u) {
            v += float(bias[grain_offset_2d(uint(eid), p.H, h)]);
        }
        acc = fma(w, v, acc);
    }

    out[grain_offset_2d(m, p.out_stride, h)] = bfloat(acc);
}

// Exact GPT-OSS clamped SwiGLU activation (FP32 inputs -> BF16 output):
//   g = min(gate, limit)
//   u = clamp(up, -limit, limit)
//   y = g * (1.0f / (1.0f + exp(-alpha * g))) * (u + 1.0f)
// Supports both separate gate/up buffers (`interleaved == 0`) and interleaved
// `[g0, u0, g1, u1, ...]` layout in `gate_buf` (`interleaved == 1`).
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(I, 256), M, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void gpt_oss_swiglu_clamp(
    device const float* gate_buf           [[buffer(0)]],
    device const float* up_buf             [[buffer(1)]],
    device bfloat* out                     [[buffer(2)]],
    constant GrainGptOssSwigluParams& p    [[buffer(3)]],
    uint2 gid                              [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint m = gid.y;
    if (m >= p.M || i >= p.I) {
        return;
    }

    float g_raw = 0.0f;
    float u_raw = 0.0f;
    if (p.interleaved == 0u) {
        g_raw = gate_buf[grain_offset_2d(m, p.gate_stride, i)];
        u_raw = up_buf[grain_offset_2d(m, p.up_stride, i)];
    } else {
        const ulong row_base = grain_offset_2d(m, p.gate_stride, 0u);
        g_raw = gate_buf[row_base + 2ull * ulong(i)];
        u_raw = gate_buf[row_base + 2ull * ulong(i) + 1ull];
    }

    const float g = min(g_raw, p.limit);
    const float u = clamp(u_raw, -p.limit, p.limit);
    const float neg_ag = -p.alpha * g;
    const float sig = (neg_ag > 88.0f) ? 0.0f : (1.0f / (1.0f + exp(neg_ag)));
    const float y = g * sig * (u + 1.0f);

    out[grain_offset_2d(m, p.out_stride, i)] = bfloat(y);
}
