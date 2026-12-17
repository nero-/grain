#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/m3_spec_loop.h"

using namespace metal;

// Overflow-safe exact IEEE-754 FP32 tanh: for |z| >= 20.0f, tanh(z) == +/-1.0f to 0 ULP,
// preventing Inf/Inf NaN on |x| = 1e5 outliers while preserving +/-INFINITY inputs via isfinite guard.
GRAIN_INLINE float grain_safe_tanh_f32(float z) {
    if (z >= 20.0f) return 1.0f;
    if (z <= -20.0f) return -1.0f;
    return tanh(z);
}

GRAIN_INLINE float grain_safe_sigmoid_f32(float z) {
    if (z >= 0.0f) {
        const float e = exp(-z);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(z);
    return e / (1.0f + e);
}

// Cross-pass middle-cycle loop controller for physical layers 6..17 across passes p in {0, 1, 2}:
//   g = sigmoid(gain_proj[pass_idx](down) + gain_bias[pass_idx])
//   f = sigmoid(forget_proj[pass_idx](down) + forget_bias[pass_idx])
//   h_out = bfloat(f * float(h_prev) + g * float(h_cur))
//
// Layout:
//   h_prev      : [M, in_stride] (BF16)
//   h_cur       : [M, in_stride] (BF16)
//   down        : [M, rank] (BF16)
//   gain_w      : [num_passes, H, rank] (BF16, indexed by pass_idx)
//   forget_w    : [num_passes, H, rank] (BF16, indexed by pass_idx)
//   gain_bias   : [num_passes, H] (FP32, indexed by pass_idx)
//   forget_bias : [num_passes, H] (FP32, indexed by pass_idx)
//   h_out       : [M, out_stride] (BF16)
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(H, 256), M, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void loop_controller_gate_bf16(
    device const bfloat* h_prev         [[buffer(0)]],
    device const bfloat* h_cur          [[buffer(1)]],
    device const bfloat* down           [[buffer(2)]],
    device const bfloat* gain_w         [[buffer(3)]],
    device const bfloat* forget_w       [[buffer(4)]],
    device const float* gain_bias       [[buffer(5)]],
    device const float* forget_bias     [[buffer(6)]],
    device bfloat* h_out                [[buffer(7)]],
    constant GrainLoopControllerParams& p [[buffer(8)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x * 256u + tid;
    const uint m = tgid.y;
    if (m >= p.M || p.H == 0u) {
        return;
    }

    const uint rank = p.rank;
    const ulong down_base = ulong(m) * ulong(rank);
    const ulong pass_w_base = ulong(p.pass_idx) * ulong(p.H) * ulong(rank);
    const ulong pass_b_base = ulong(p.pass_idx) * ulong(p.H);

    threadgroup float tg_down[256];

    float g_logit = (h < p.H) ? gain_bias[pass_b_base + h] : 0.0f;
    float f_logit = (h < p.H) ? forget_bias[pass_b_base + h] : 0.0f;

    const ulong w_row_off = pass_w_base + ulong(h) * ulong(rank);

    for (uint r_base = 0u; r_base < rank; r_base += 256u) {
        const uint r_chunk = min(256u, rank - r_base);
        if (tid < r_chunk) {
            tg_down[tid] = float(down[down_base + r_base + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (h < p.H) {
            for (uint j = 0u; j < r_chunk; ++j) {
                const float dv = tg_down[j];
                const ulong idx = w_row_off + r_base + j;
                g_logit = fma(float(gain_w[idx]), dv, g_logit);
                f_logit = fma(float(forget_w[idx]), dv, f_logit);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (h >= p.H) {
        return;
    }

    const float g = grain_safe_sigmoid_f32(g_logit);
    const float f = grain_safe_sigmoid_f32(f_logit);
    const ulong in_off = grain_offset_2d(m, p.in_stride, h);
    const float prev_v = float(h_prev[in_off]);
    const float cur_v = float(h_cur[in_off]);
    h_out[grain_offset_2d(m, p.out_stride, h)] = bfloat(fma(f, prev_v, g * cur_v));
}

// Fused Q/K L2-norm clipping (`q_l2_clip` via `qk_clip_threshold`, `rel_l2_clip` via
// `rel_clip_threshold`, with optional learned per-head/dim scale when `flags & 1u`) +
// `use_value_norm_no_gamma` (RMSNorm without gamma on V heads).
//
// Layout:
//   Q_in, Q_out : [M, num_q_heads * head_dim]  (row stride = p.in_stride / p.out_stride if >= num_q_heads*D, else packed)
//   K_in, K_out : [M, num_kv_heads * head_dim] (packed stride = num_kv_heads * head_dim)
//   V_in, V_out : [M, num_kv_heads * head_dim] (packed stride = num_kv_heads * head_dim)
//   q_scale     : [num_q_heads, head_dim] (FP32, used when flags & 1u != 0)
//   k_scale     : [num_kv_heads, head_dim] (FP32, used when flags & 1u != 0)
//
// Dispatch:
//   threadgroupsPerGrid   = (num_q_heads + 2 * num_kv_heads, M, 1)
//   threadsPerThreadgroup = (128, 1, 1)
[[kernel]] void qk_l2_clip_value_norm_bf16(
    device const bfloat* Q_in           [[buffer(0)]],
    device const bfloat* K_in           [[buffer(1)]],
    device const bfloat* V_in           [[buffer(2)]],
    device const float* q_scale         [[buffer(3)]],
    device const float* k_scale         [[buffer(4)]],
    device bfloat* Q_out                [[buffer(5)]],
    device bfloat* K_out                [[buffer(6)]],
    device bfloat* V_out                [[buffer(7)]],
    constant GrainLoopControllerParams& p [[buffer(8)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]])
{
    const uint head_slot = tgid.x;
    const uint m = tgid.y;
    const uint D = p.head_dim;
    const uint total_heads = p.num_q_heads + 2u * p.num_kv_heads;
    if (m >= p.M || head_slot >= total_heads || D == 0u) {
        return;
    }

    const uint q_row_stride = max(p.in_stride, p.num_q_heads * D);
    const uint q_out_stride = max(p.out_stride, p.num_q_heads * D);
    const uint kv_row_stride = p.num_kv_heads * D;

    const bool is_q = (head_slot < p.num_q_heads);
    const bool is_k = (!is_q) && (head_slot < p.num_q_heads + p.num_kv_heads);
    const uint local_h = is_q ? head_slot : (is_k ? (head_slot - p.num_q_heads) : (head_slot - p.num_q_heads - p.num_kv_heads));

    device const bfloat* src_ptr = is_q ? (Q_in + grain_offset_2d(m, q_row_stride, local_h * D))
                                        : (is_k ? (K_in + grain_offset_2d(m, kv_row_stride, local_h * D))
                                                : (V_in + grain_offset_2d(m, kv_row_stride, local_h * D)));
    device bfloat* dst_ptr = is_q ? (Q_out + grain_offset_2d(m, q_out_stride, local_h * D))
                                  : (is_k ? (K_out + grain_offset_2d(m, kv_row_stride, local_h * D))
                                          : (V_out + grain_offset_2d(m, kv_row_stride, local_h * D)));

    threadgroup float tg_max[4];
    threadgroup float tg_sq[4];
    threadgroup float tg_mult;

    // Max-abs pre-pass so L2/RMS norm never overflows even for |x| = 1e5..1e35.
    float local_max = 0.0f;
    for (uint d = tid; d < D; d += 128u) {
        local_max = max(local_max, fabs(float(src_ptr[d])));
    }
    const float sg_max = simd_max(local_max);
    if (lane == 0u) {
        tg_max[simd_id] = sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float v = (lane < 4u) ? tg_max[lane] : 0.0f;
        const float all_max = simd_max(v);
        if (lane == 0u) {
            tg_max[0] = all_max;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float amax = tg_max[0];
    const float inv_amax = (amax > 0.0f && isfinite(amax)) ? (1.0f / amax) : 0.0f;

    float local_sq = 0.0f;
    for (uint d = tid; d < D; d += 128u) {
        const float xs = float(src_ptr[d]) * inv_amax;
        local_sq = fma(xs, xs, local_sq);
    }
    const float sg_sq = simd_sum(local_sq);
    if (lane == 0u) {
        tg_sq[simd_id] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float v = (lane < 4u) ? tg_sq[lane] : 0.0f;
        const float total_sq = simd_sum(v);
        if (lane == 0u) {
            float mult = 1.0f;
            if (is_q || is_k) {
                const float thresh = is_q ? p.qk_clip_threshold
                                          : ((p.rel_clip_threshold > 0.0f) ? p.rel_clip_threshold : p.qk_clip_threshold);
                if (thresh > 0.0f && amax > 0.0f && isfinite(amax)) {
                    const float norm = amax * sqrt(total_sq + p.eps * (inv_amax * inv_amax));
                    if (norm > thresh) {
                        mult = thresh / norm;
                    }
                }
            } else {
                // use_value_norm_no_gamma: exact RMSNorm without gamma
                if (amax > 0.0f && isfinite(amax)) {
                    const float mean_sq_s = total_sq / float(D);
                    const float eps_s = p.eps * (inv_amax * inv_amax);
                    mult = (1.0f / amax) * rsqrt(mean_sq_s + eps_s);
                } else {
                    mult = 0.0f;
                }
            }
            tg_mult = mult;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float mult = tg_mult;
    const bool use_scale = ((p.flags & 1u) != 0u) && (is_q || is_k);
    device const float* scale_ptr = is_q ? (q_scale + ulong(local_h) * ulong(D))
                                         : (k_scale + ulong(local_h) * ulong(D));

    for (uint d = tid; d < D; d += 128u) {
        float val = float(src_ptr[d]) * mult;
        if (use_scale) {
            val *= scale_ptr[d];
        }
        dst_ptr[d] = bfloat(val);
    }
}

// Exact logit softcapping (`softcap * tanh(x / softcap)`) with strict -inf preservation
// for masked/padded vocabulary tokens (`token_id >= valid_vocab_size` -> -INFINITY, and
// any pre-existing -INFINITY input stays -INFINITY rather than clamping to -softcap).
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(vocab_size, 256), M, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void logit_softcap_bf16_to_f32(
    device const bfloat* logits_in      [[buffer(0)]],
    device float* logits_out            [[buffer(1)]],
    constant GrainLoopControllerParams& p [[buffer(2)]],
    uint2 gid                           [[thread_position_in_grid]])
{
    const uint v = gid.x;
    const uint m = gid.y;
    if (m >= p.M || v >= p.vocab_size) {
        return;
    }

    const uint valid_v = (p.valid_vocab_size > 0u) ? min(p.valid_vocab_size, p.vocab_size) : p.vocab_size;
    const ulong out_off = grain_offset_2d(m, p.out_stride, v);
    if (v >= valid_v) {
        logits_out[out_off] = -INFINITY;
        return;
    }

    const float x = float(logits_in[grain_offset_2d(m, p.in_stride, v)]);
    if (!isfinite(x)) {
        // Preserve -inf / +inf / NaN without collapsing -inf to -softcap!
        logits_out[out_off] = x;
        return;
    }

    if (p.softcap > 0.0f) {
        logits_out[out_off] = p.softcap * grain_safe_tanh_f32(x / p.softcap);
    } else {
        logits_out[out_off] = x;
    }
}
