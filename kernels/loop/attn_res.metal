#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/m3_spec_loop.h"

using namespace metal;

// Attention-weighted residual mixing (Inkling-2-Mini attn_res):
//   scores[s] = dot(rmsnorm(src[s], rms_weight, eps), query) / sqrt(H)   [FP32]
//   weights   = softmax(scores[0..num_sources))                          [FP32, max-shifted]
//   out[m, h] = bfloat(sum_s weights[s] * float(src[s, m, h]))           [FP32 -> BF16]
//
// Layout:
//   sources    : [num_sources, M, src_stride] (BF16)
//   query      : [M, query_stride] (BF16) when query_stride > 0, or broadcast [H] when query_stride == 0
//   rms_weight : [H] (FP32; pass all-1.0f for unit-gamma RMSNorm)
//   out        : [M, out_stride] (BF16)
//
// Supports M >= 1 and num_sources in [1..32], arbitrary H, and |x| = 1e5 outliers without overflow.
//
// Dispatch:
//   threadgroupsPerGrid   = (M, 1, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void attn_res_mix_bf16(
    device const bfloat* sources      [[buffer(0)]],
    device const bfloat* query        [[buffer(1)]],
    device const float* rms_weight    [[buffer(2)]],
    device bfloat* out                [[buffer(3)]],
    constant GrainAttnResParams& p    [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    const uint m = tgid;
    if (m >= p.M || p.H == 0u) {
        return;
    }

    const uint H = p.H;
    const uint S = min(p.num_sources, 32u);
    const ulong out_base = grain_offset_2d(m, p.out_stride, 0u);
    if (S == 0u) {
        for (uint h = tid; h < H; h += 256u) {
            out[out_base + h] = bfloat(0.0f);
        }
        return;
    }

    const ulong q_base = (p.query_stride > 0u) ? grain_offset_2d(m, p.query_stride, 0u) : 0ull;
    const ulong src_layer_stride = ulong(p.M) * ulong(p.src_stride);
    const float inv_sqrt_h = rsqrt(float(H));

    threadgroup float tg_sq[8];
    threadgroup float tg_dot[8];
    threadgroup float tg_max[8];
    threadgroup float tg_scores[32];
    threadgroup float tg_weights[32];

    // Pass 1: Compute RMSNorm-normalized attention score for each source s in [0, S).
    // Uses max-abs scaling so |x| = 1e5..1e35 never overflows FP32 sum-of-squares.
    for (uint s = 0u; s < S; ++s) {
        const ulong s_base = ulong(s) * src_layer_stride + grain_offset_2d(m, p.src_stride, 0u);

        float local_max = 0.0f;
        for (uint h = tid; h < H; h += 256u) {
            local_max = max(local_max, fabs(float(sources[s_base + h])));
        }
        const float sg_max = simd_max(local_max);
        if (lane == 0u) {
            tg_max[simd_id] = sg_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            const float v = (lane < 8u) ? tg_max[lane] : 0.0f;
            const float m_all = simd_max(v);
            if (lane == 0u) {
                tg_max[0] = m_all;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float amax = tg_max[0];
        const float inv_amax = (amax > 0.0f && isfinite(amax)) ? (1.0f / amax) : 0.0f;

        float local_sq = 0.0f;
        float local_dot = 0.0f;
        for (uint h = tid; h < H; h += 256u) {
            const float x = float(sources[s_base + h]);
            const float xs = x * inv_amax;
            local_sq = fma(xs, xs, local_sq);
            const float qv = float(query[q_base + h]);
            const float gw = rms_weight[h];
            local_dot = fma(xs * gw, qv, local_dot);
        }

        const float sg_sq = simd_sum(local_sq);
        const float sg_dot = simd_sum(local_dot);
        if (lane == 0u) {
            tg_sq[simd_id] = sg_sq;
            tg_dot[simd_id] = sg_dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            const float sq_v = (lane < 8u) ? tg_sq[lane] : 0.0f;
            const float dot_v = (lane < 8u) ? tg_dot[lane] : 0.0f;
            const float total_sq = simd_sum(sq_v);
            const float total_dot = simd_sum(dot_v);
            if (lane == 0u) {
                float score = 0.0f;
                if (amax > 0.0f && isfinite(amax)) {
                    const float mean_sq_scaled = total_sq / float(H);
                    const float eps_scaled = p.eps * (inv_amax * inv_amax);
                    const float inv_rms_scaled = rsqrt(mean_sq_scaled + eps_scaled);
                    // (x / amax) * (1 / sqrt(mean((x/amax)^2) + eps/amax^2)) == x / sqrt(mean(x^2) + eps)
                    score = (total_dot * inv_rms_scaled) * inv_sqrt_h;
                }
                tg_scores[s] = score;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Pass 2: Numerically stable softmax across S sources in FP32.
    if (tid == 0u) {
        float max_sc = tg_scores[0];
        for (uint s = 1u; s < S; ++s) {
            max_sc = max(max_sc, tg_scores[s]);
        }
        float sum_exp = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            const float e = exp(tg_scores[s] - max_sc);
            tg_weights[s] = e;
            sum_exp += e;
        }
        const float inv_sum = (sum_exp > 0.0f && isfinite(sum_exp)) ? (1.0f / sum_exp) : (1.0f / float(S));
        for (uint s = 0u; s < S; ++s) {
            tg_weights[s] *= inv_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3: FP32 weighted sum across sources -> BF16 output.
    for (uint h = tid; h < H; h += 256u) {
        float acc = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            const ulong s_base = ulong(s) * src_layer_stride + grain_offset_2d(m, p.src_stride, 0u);
            acc = fma(tg_weights[s], float(sources[s_base + h]), acc);
        }
        out[out_base + h] = bfloat(acc);
    }
}
