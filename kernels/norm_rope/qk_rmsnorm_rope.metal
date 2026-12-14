#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/norm_rope.h"

using namespace metal;

// Fused per-head Q/K RMSNorm + NeoX-style RoPE operating in-place on
// Q: [M, q_stride] (>= num_q_heads * head_dim) and K: [M, k_stride] (>= num_kv_heads * head_dim).
//
// - FP32 sum-of-squares, FP32 per-head gains (q_weight[D], k_weight[D]), FP32 trig.
// - NeoX pairing: (d, d + rotary_dim/2) with inv_freq(d) = rope_theta^(-2*d / rotary_dim).
// - Negative position_ids[m] (< 0) cleanly skip inactive/padded rows.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(num_q_heads + num_kv_heads, 4), M, 1)
//   threadsPerThreadgroup = (128, 1, 1) (4 simdgroups, 1 head per simdgroup)
[[kernel]] void qk_rmsnorm_rope_bf16(
    device bfloat* Q                    [[buffer(0)]],
    device bfloat* K                    [[buffer(1)]],
    device const float* q_weight        [[buffer(2)]],
    device const float* k_weight        [[buffer(3)]],
    device const int* position_ids      [[buffer(4)]],
    constant GrainQkNormRopeParams& p   [[buffer(5)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]])
{
    const uint m = tgid.y;
    const uint total_heads = p.num_q_heads + p.num_kv_heads;
    const uint h_global = tgid.x * 4u + simd_id;
    if (m >= p.M || h_global >= total_heads || p.head_dim == 0u) {
        return;
    }

    const int pos = position_ids[m];
    if (pos < 0) {
        return;
    }

    const bool is_q = (h_global < p.num_q_heads);
    const uint head_idx = is_q ? h_global : (h_global - p.num_q_heads);
    const uint D = p.head_dim;
    const uint rot_dim = (p.rotary_dim == 0u || p.rotary_dim > D) ? D : p.rotary_dim;
    const uint half_rot = rot_dim >> 1u;

    device bfloat* head_ptr = is_q
        ? (Q + grain_offset_2d(m, p.q_stride, head_idx * D))
        : (K + grain_offset_2d(m, p.k_stride, head_idx * D));
    device const float* w_ptr = is_q ? q_weight : k_weight;

    // 1) Per-head FP32 RMSNorm variance
    float sum_sq = 0.0f;
    for (uint i = lane; i < D; i += 32u) {
        const float v = float(head_ptr[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    const float total_sq = simd_sum(sum_sq);
    const float inv_rms = 1.0f / sqrt(total_sq / float(D) + p.eps);

    // 2) Apply RMSNorm + NeoX RoPE on paired [0..half_rot) & [half_rot..rot_dim)
    const float fpos = float(pos);
    const float log_theta = log(p.rope_theta);
    for (uint d = lane; d < half_rot; d += 32u) {
        const uint d2 = d + half_rot;
        const float x0 = float(head_ptr[d]) * inv_rms * w_ptr[d];
        const float x1 = float(head_ptr[d2]) * inv_rms * w_ptr[d2];

        const float exponent = -float(2u * d) / float(rot_dim);
        const float inv_freq = exp(exponent * log_theta);
        const float angle = fpos * inv_freq;
        float c;
        const float s = sincos(angle, c);

        head_ptr[d]  = bfloat(fma(x0, c, -x1 * s));
        head_ptr[d2] = bfloat(fma(x1, c,  x0 * s));
    }

    // 3) RMSNorm-only tail when rotary_dim < head_dim
    for (uint i = rot_dim + lane; i < D; i += 32u) {
        head_ptr[i] = bfloat(float(head_ptr[i]) * inv_rms * w_ptr[i]);
    }
}
