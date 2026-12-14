#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/norm_rope.h"

using namespace metal;

// Fused SwiGLU activation: out[m, i] = bfloat(silu(gate[m, i]) * up[m, i])
// Computed in FP32 (`silu(g) = g / (1 + exp(-g))`), BF16 I/O.
// Supports 3 layouts via `p.layout`:
//   0 = separate buffers: gate[M, gate_stride], up[M, up_stride]
//   1 = concatenated [M, 2*I]: gate = gate_buf[m, 0..I), up = gate_buf[m, I..2*I)
//   2 = pair-interleaved [M, 2*I]: gate = gate_buf[m, 2*i], up = gate_buf[m, 2*i+1]
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(I, 256), M, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void swiglu_bf16(
    device const bfloat* gate       [[buffer(0)]],
    device const bfloat* up         [[buffer(1)]],
    device bfloat* out              [[buffer(2)]],
    constant GrainSwigluParams& p   [[buffer(3)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint m = gid.y;
    if (m >= p.M || i >= p.I) {
        return;
    }

    float g = 0.0f;
    float u = 0.0f;
    if (p.layout == 0u) {
        g = float(gate[grain_offset_2d(m, p.gate_stride, i)]);
        u = float(up[grain_offset_2d(m, p.up_stride, i)]);
    } else if (p.layout == 1u) {
        const ulong row_base = grain_offset_2d(m, p.gate_stride, 0u);
        g = float(gate[row_base + i]);
        u = float(gate[row_base + p.I + i]);
    } else {
        const ulong row_base = grain_offset_2d(m, p.gate_stride, 0u);
        g = float(gate[row_base + 2u * i]);
        u = float(gate[row_base + 2u * i + 1u]);
    }

    const float silu_g = g / (1.0f + exp(-g));
    out[grain_offset_2d(m, p.out_stride, i)] = bfloat(silu_g * u);
}
