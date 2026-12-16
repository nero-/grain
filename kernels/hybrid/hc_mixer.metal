#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/hybrid_sidecar.h"

using namespace metal;

// 4-Stream Hyper-Connections (mHC) Pre-Branch Mixer (FP32 accumulation -> BF16):
//   out[m, h] = bfloat(sum_{s=0..num_streams-1} H_pre[s] * float(streams[m, s, h]))
//
// Stream tensor layout: [M, num_streams, stream_stride]
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(H, 256), M, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void hc_4stream_pre_bf16(
    device const bfloat* streams          [[buffer(0)]],
    device const float* H_pre             [[buffer(1)]],
    device bfloat* out                    [[buffer(2)]],
    constant GrainHcMixParams& p          [[buffer(3)]],
    uint2 gid                             [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (m >= p.M || h >= p.H) {
        return;
    }

    const uint S = (p.num_streams > 0u) ? p.num_streams : 4u;
    const ulong s_stride = ulong(p.stream_stride);
    const ulong m_base = ulong(m) * ulong(S) * s_stride + ulong(h);

    float acc = 0.0f;
    if (S == 4u) {
        acc = fma(H_pre[0], float(streams[m_base]), acc);
        acc = fma(H_pre[1], float(streams[m_base + s_stride]), acc);
        acc = fma(H_pre[2], float(streams[m_base + 2ull * s_stride]), acc);
        acc = fma(H_pre[3], float(streams[m_base + 3ull * s_stride]), acc);
    } else {
        for (uint s = 0u; s < S; ++s) {
            acc = fma(H_pre[s], float(streams[m_base + ulong(s) * s_stride]), acc);
        }
    }

    out[grain_offset_2d(m, p.out_stride, h)] = bfloat(acc);
}

// 4-Stream Hyper-Connections (mHC) Post-Branch Residual Update (FP32 accumulation -> BF16):
//   streams_out[m, s, h] = bfloat(
//       sum_{j=0..num_streams-1} H_res[s * num_streams + j] * float(streams_in[m, j, h])
//       + H_post[s] * float(branch_out[m, h]))
//
// Reads all input streams into registers before storing, so in-place aliasing
// (`streams_out == streams_in`) is also safe for the 4-stream path.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(H, 256), M, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void hc_4stream_post_bf16(
    device const bfloat* streams_in       [[buffer(0)]],
    device const bfloat* branch_out       [[buffer(1)]],
    device const float* H_res             [[buffer(2)]],
    device const float* H_post            [[buffer(3)]],
    device bfloat* streams_out            [[buffer(4)]],
    constant GrainHcMixParams& p          [[buffer(5)]],
    uint2 gid                             [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (m >= p.M || h >= p.H) {
        return;
    }

    const uint S = (p.num_streams > 0u) ? p.num_streams : 4u;
    const ulong s_stride = ulong(p.stream_stride);
    const ulong m_base = ulong(m) * ulong(S) * s_stride + ulong(h);
    const float b_val = float(branch_out[grain_offset_2d(m, p.out_stride, h)]);

    if (S == 4u) {
        const float x0 = float(streams_in[m_base]);
        const float x1 = float(streams_in[m_base + s_stride]);
        const float x2 = float(streams_in[m_base + 2ull * s_stride]);
        const float x3 = float(streams_in[m_base + 3ull * s_stride]);

        GRAIN_UNROLL_FULL
        for (uint s = 0u; s < 4u; ++s) {
            const uint r = s * 4u;
            float acc = H_post[s] * b_val;
            acc = fma(H_res[r + 0u], x0, acc);
            acc = fma(H_res[r + 1u], x1, acc);
            acc = fma(H_res[r + 2u], x2, acc);
            acc = fma(H_res[r + 3u], x3, acc);
            streams_out[m_base + ulong(s) * s_stride] = bfloat(acc);
        }
    } else {
        for (uint s = 0u; s < S; ++s) {
            float acc = H_post[s] * b_val;
            const ulong r = ulong(s) * ulong(S);
            for (uint j = 0u; j < S; ++j) {
                acc = fma(H_res[r + j], float(streams_in[m_base + ulong(j) * s_stride]), acc);
            }
            streams_out[m_base + ulong(s) * s_stride] = bfloat(acc);
        }
    }
}
