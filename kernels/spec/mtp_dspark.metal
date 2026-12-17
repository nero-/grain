#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/m3_spec_loop.h"

using namespace metal;

GRAIN_INLINE float grain_mtp_sigmoid_f32(float z) {
    if (z >= 0.0f) {
        const float e = exp(-z);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(z);
    return e / (1.0f + e);
}

GRAIN_INLINE float grain_mtp_tanh_f32(float z) {
    if (z >= 20.0f) return 1.0f;
    if (z <= -20.0f) return -1.0f;
    return tanh(z);
}

// ===========================================================================
// 1. mtp_fuse_embed_hidden_bf16 (Qwen4-35B-A3B Multi-Token Prediction Fusion)
// ===========================================================================
//
// Fuses exact Qwen4-35B-A3B MTP conditioning in FP32 -> BF16:
//   e_norm = rmsnorm(embed,  pre_fc_norm_embedding, eps)
//   h_norm = rmsnorm(hidden, pre_fc_norm_hidden,    eps)
//   out[b, o] = bfloat(dot(fc_embedding[o, :], e_norm) + dot(fc_hidden[o, :], h_norm))
//
// Layout:
//   embed                 : [B, in_stride] (BF16)
//   hidden                : [B, in_stride] (BF16)
//   pre_fc_norm_embedding : [H] (FP32)
//   pre_fc_norm_hidden    : [H] (FP32)
//   fc_embedding          : [H, H] (BF16, NT row-major)
//   fc_hidden             : [H, H] (BF16, NT row-major)
//   out                   : [B, out_stride] (BF16)
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(H, 4), B, 1)
//   threadsPerThreadgroup = (128, 1, 1) (4 simdgroups, 1 output dim o per simdgroup)
[[kernel]] void mtp_fuse_embed_hidden_bf16(
    device const bfloat* embed                 [[buffer(0)]],
    device const bfloat* hidden                [[buffer(1)]],
    device const float* pre_fc_norm_embedding  [[buffer(2)]],
    device const float* pre_fc_norm_hidden     [[buffer(3)]],
    device const bfloat* fc_embedding          [[buffer(4)]],
    device const bfloat* fc_hidden             [[buffer(5)]],
    device bfloat* out                         [[buffer(6)]],
    constant GrainMtpDsparkParams& p           [[buffer(7)]],
    uint2 tgid                                 [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint simd_id                               [[simdgroup_index_in_threadgroup]],
    uint lane                                  [[thread_index_in_simdgroup]])
{
    const uint o = tgid.x * 4u + simd_id;
    const uint b = tgid.y;
    const uint H = p.H;
    if (b >= p.B || H == 0u) {
        return;
    }

    const ulong e_base = grain_offset_2d(b, p.in_stride, 0u);
    const ulong h_base = grain_offset_2d(b, p.in_stride, 0u);

    threadgroup float tg_e_max[4];
    threadgroup float tg_h_max[4];
    threadgroup float tg_e_sq[4];
    threadgroup float tg_h_sq[4];
    threadgroup float tg_inv_e;
    threadgroup float tg_inv_h;

    // Step 1: Cooperative overflow-safe max-abs + RMSNorm inverse scale for embed & hidden
    float le_max = 0.0f;
    float lh_max = 0.0f;
    for (uint k = tid; k < H; k += 128u) {
        le_max = max(le_max, fabs(float(embed[e_base + k])));
        lh_max = max(lh_max, fabs(float(hidden[h_base + k])));
    }
    const float sge_max = simd_max(le_max);
    const float sgh_max = simd_max(lh_max);
    if (lane == 0u) {
        tg_e_max[simd_id] = sge_max;
        tg_h_max[simd_id] = sgh_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float ve = (lane < 4u) ? tg_e_max[lane] : 0.0f;
        const float vh = (lane < 4u) ? tg_h_max[lane] : 0.0f;
        const float me = simd_max(ve);
        const float mh = simd_max(vh);
        if (lane == 0u) {
            tg_e_max[0] = me;
            tg_h_max[0] = mh;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float amax_e = tg_e_max[0];
    const float amax_h = tg_h_max[0];
    const float inv_ae = (amax_e > 0.0f && isfinite(amax_e)) ? (1.0f / amax_e) : 0.0f;
    const float inv_ah = (amax_h > 0.0f && isfinite(amax_h)) ? (1.0f / amax_h) : 0.0f;

    float le_sq = 0.0f;
    float lh_sq = 0.0f;
    for (uint k = tid; k < H; k += 128u) {
        const float es = float(embed[e_base + k]) * inv_ae;
        const float hs = float(hidden[h_base + k]) * inv_ah;
        le_sq = fma(es, es, le_sq);
        lh_sq = fma(hs, hs, lh_sq);
    }
    const float sge_sq = simd_sum(le_sq);
    const float sgh_sq = simd_sum(lh_sq);
    if (lane == 0u) {
        tg_e_sq[simd_id] = sge_sq;
        tg_h_sq[simd_id] = sgh_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float ve = (lane < 4u) ? tg_e_sq[lane] : 0.0f;
        const float vh = (lane < 4u) ? tg_h_sq[lane] : 0.0f;
        const float te = simd_sum(ve);
        const float th = simd_sum(vh);
        if (lane == 0u) {
            tg_inv_e = (amax_e > 0.0f && isfinite(amax_e))
                ? (inv_ae * rsqrt(te / float(H) + p.eps * (inv_ae * inv_ae)))
                : 0.0f;
            tg_inv_h = (amax_h > 0.0f && isfinite(amax_h))
                ? (inv_ah * rsqrt(th / float(H) + p.eps * (inv_ah * inv_ah)))
                : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (o >= H) {
        return;
    }

    const float inv_rms_e = tg_inv_e;
    const float inv_rms_h = tg_inv_h;
    const ulong w_row_base = ulong(o) * ulong(H);

    // Step 2: Simdgroup-parallel fused projection dot product in FP32
    float acc = 0.0f;
    const uint vec_H = H & ~3u;
    if (((e_base & 3ull) == 0ull) && ((w_row_base & 3ull) == 0ull) && vec_H > 0u) {
        const device bfloat4* e4  = reinterpret_cast<device const bfloat4*>(embed + e_base);
        const device bfloat4* h4  = reinterpret_cast<device const bfloat4*>(hidden + h_base);
        const device float4*  ne4 = reinterpret_cast<device const float4*>(pre_fc_norm_embedding);
        const device float4*  nh4 = reinterpret_cast<device const float4*>(pre_fc_norm_hidden);
        const device bfloat4* we4 = reinterpret_cast<device const bfloat4*>(fc_embedding + w_row_base);
        const device bfloat4* wh4 = reinterpret_cast<device const bfloat4*>(fc_hidden + w_row_base);
        const uint nvec = vec_H >> 2u;
        float4 acc4 = float4(0.0f);
        for (uint v = lane; v < nvec; v += 32u) {
            const float4 en = float4(e4[v]) * inv_rms_e * ne4[v];
            const float4 hn = float4(h4[v]) * inv_rms_h * nh4[v];
            acc4 = fma(en, float4(we4[v]), acc4);
            acc4 = fma(hn, float4(wh4[v]), acc4);
        }
        acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
        for (uint k = vec_H + lane; k < H; k += 32u) {
            const float en = float(embed[e_base + k]) * inv_rms_e * pre_fc_norm_embedding[k];
            const float hn = float(hidden[h_base + k]) * inv_rms_h * pre_fc_norm_hidden[k];
            acc = fma(en, float(fc_embedding[w_row_base + k]), acc);
            acc = fma(hn, float(fc_hidden[w_row_base + k]), acc);
        }
    } else {
        for (uint k = lane; k < H; k += 32u) {
            const float en = float(embed[e_base + k]) * inv_rms_e * pre_fc_norm_embedding[k];
            const float hn = float(hidden[h_base + k]) * inv_rms_h * pre_fc_norm_hidden[k];
            acc = fma(en, float(fc_embedding[w_row_base + k]), acc);
            acc = fma(hn, float(fc_hidden[w_row_base + k]), acc);
        }
    }

    const float total = simd_sum(acc);
    if (lane == 0u) {
        out[grain_offset_2d(b, p.out_stride, o)] = bfloat(total);
    }
}

// ===========================================================================
// 2. dspark_markov_step_bf16 (Inkling-2-Mini DSpark Markov rnn_hidden step)
// ===========================================================================
//
// Updates per-slot FP32 Markov `rnn_hidden` (`markov_rank = 256`) recurrence state
// in ContinuationPool and emits block-8 draft proposal states:
//   u[r]     = dot(W_in[r, 0..H), hidden_in[b, 0..H))
//   v[r]     = dot(W_rec[r, 0..R), s_prev[slot, 0..R))
//   g[r]     = sigmoid(u[r] + v[r] + gate_bias[r])
//   s_new[r] = (1 - g[r]) * s_prev[r] + g[r] * tanh(u[r] + v[r])
//   draft_states[b, t, r] = bfloat(silu(s_new[r] + step_proj[t, r]))   for t in 0..block_size-1
//
// STRICT NULL-ROW-0 IMMUTABILITY:
//   If `slot < 0 || uint(slot) == p.null_row_index || uint(slot) >= p.num_state_rows`,
//   the kernel uses zeroed `s_prev` and NEVER writes to `rnn_state_pool`.
//
// Dispatch:
//   threadgroupsPerGrid   = (B, 1, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void dspark_markov_step_bf16(
    device const bfloat* hidden_in     [[buffer(0)]], // [B, in_stride]
    device const bfloat* W_in          [[buffer(1)]], // [markov_rank, H]
    device const bfloat* W_rec         [[buffer(2)]], // [markov_rank, markov_rank]
    device const float* gate_bias      [[buffer(3)]], // [markov_rank]
    device const bfloat* step_proj     [[buffer(4)]], // [block_size, markov_rank]
    device const int* slot_ids         [[buffer(5)]], // [B]
    device float* rnn_state_pool       [[buffer(6)]], // [num_state_rows, markov_rank]
    device bfloat* draft_states_out    [[buffer(7)]], // [B * block_size, out_stride]
    constant GrainMtpDsparkParams& p   [[buffer(8)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]])
{
    const uint b = tgid;
    const uint R = p.markov_rank;
    const uint H = p.H;
    if (b >= p.B || R == 0u) {
        return;
    }

    const int slot_i = slot_ids[b];
    const bool valid_slot = (slot_i >= 0) &&
                            (uint(slot_i) != p.null_row_index) &&
                            (uint(slot_i) < p.num_state_rows);
    const ulong state_base = valid_slot ? (ulong(uint(slot_i)) * ulong(R)) : 0ull;
    const ulong h_base = grain_offset_2d(b, p.in_stride, 0u);
    const uint out_stride = max(p.out_stride, R);

    threadgroup float tg_chunk[256];
    threadgroup float tg_prev_full[1024];

    // Preload s_prev into threadgroup memory when R <= 1024 (fast path for markov_rank = 256)
    const bool prev_in_tg = (R <= 1024u);
    if (prev_in_tg) {
        for (uint r = tid; r < R; r += 256u) {
            tg_prev_full[r] = valid_slot ? rnn_state_pool[state_base + r] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Process each output Markov rank tile of 256 elements
    for (uint r_tile = 0u; r_tile < R; r_tile += 256u) {
        const uint r = r_tile + tid;
        const bool active_r = (r < R);

        float u_acc = 0.0f;
        const ulong win_row = ulong(r) * ulong(H);
        for (uint h0 = 0u; h0 < H; h0 += 256u) {
            const uint h_len = min(256u, H - h0);
            if (tid < h_len) {
                tg_chunk[tid] = float(hidden_in[h_base + h0 + tid]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_r) {
                for (uint j = 0u; j < h_len; ++j) {
                    u_acc = fma(float(W_in[win_row + h0 + j]), tg_chunk[j], u_acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float v_acc = 0.0f;
        const ulong wrec_row = ulong(r) * ulong(R);
        if (prev_in_tg) {
            if (active_r) {
                for (uint j = 0u; j < R; ++j) {
                    v_acc = fma(float(W_rec[wrec_row + j]), tg_prev_full[j], v_acc);
                }
            }
        } else {
            for (uint j0 = 0u; j0 < R; j0 += 256u) {
                const uint j_len = min(256u, R - j0);
                if (tid < j_len) {
                    tg_chunk[tid] = valid_slot ? rnn_state_pool[state_base + j0 + tid] : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (active_r) {
                    for (uint j = 0u; j < j_len; ++j) {
                        v_acc = fma(float(W_rec[wrec_row + j0 + j]), tg_chunk[j], v_acc);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Wait before writing rnn_state_pool so no thread reads overwritten s_prev on large R > 512.
        threadgroup_barrier(mem_flags::mem_device);

        if (active_r) {
            const float s_prev = prev_in_tg ? tg_prev_full[r] : (valid_slot ? rnn_state_pool[state_base + r] : 0.0f);
            const float sum_uv = u_acc + v_acc;
            const float g = grain_mtp_sigmoid_f32(sum_uv + gate_bias[r]);
            const float cand = grain_mtp_tanh_f32(sum_uv);
            const float s_new = fma(1.0f - g, s_prev, g * cand);

            // STRICT null-row-0 immutability
            if (valid_slot) {
                rnn_state_pool[state_base + r] = s_new;
            }

            // Emit block-8 draft proposal states: silu(s_new + step_proj[t, r])
            for (uint t = 0u; t < p.block_size; ++t) {
                const float x_t = s_new + float(step_proj[ulong(t) * ulong(R) + r]);
                const float prop = x_t * grain_mtp_sigmoid_f32(x_t);
                const uint out_row = b * p.block_size + t;
                draft_states_out[grain_offset_2d(out_row, out_stride, r)] = bfloat(prop);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
