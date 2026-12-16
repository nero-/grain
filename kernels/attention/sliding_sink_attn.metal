#include <metal_stdlib>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/moe.h"

using namespace metal;

// Exact zero-LUT FP4 E2M1 -> float2 (scaled by 2^-14) for 1 byte (2 packed nibbles).
// Enables 100% lane utilization (32 lanes x 2 elems = 64) for GPT-OSS D=64 4o6kv attention!
GRAIN_INLINE float2 grain_fp4_2_scaled_f32(uint packed2) {
    const uint h01 = ((packed2 & 0x07u) << 9u)  | ((packed2 & 0x08u) << 12u)
                   | ((packed2 & 0x70u) << 21u) | ((packed2 & 0x80u) << 24u);
    const half2 v01 = as_type<half2>(h01);
    return float2(float(v01.x), float(v01.y));
}

// KV precision mode constants for sliding_sink_attn templates:
//   0 = BF16, 1 = FP8 E4M3, 2 = 4o6kv (block-16 E2M1 + E4M3)
template <int KvMode>
GRAIN_INLINE void sliding_sink_core(
    uint row_out,
    uint b,
    uint hq,
    uint k_start,
    uint k_end,
    device const bfloat* Q,
    device const uchar* K_cache_raw,
    device const uchar* V_cache_raw,
    device const int* block_tables,
    device const float* sinks,
    device bfloat* O,
    constant GrainSlidingSinkAttnParams& p,
    threadgroup float* tg_o,
    threadgroup float* tg_m,
    threadgroup float* tg_l,
    uint tid,
    uint simd_id,
    uint lane)
{
    const uint D = p.head_dim;
    const ulong o_base = grain_offset_2d(row_out, p.o_stride, hq * D);

    if (k_start >= k_end || D == 0u || D > 256u || p.num_kv_heads == 0u || p.page_tokens == 0u ||
        (KvMode == 2 && (D & 15u) != 0u)) {
        for (uint d = tid; d < D; d += 128u) {
            O[o_base + d] = bfloat(0.0f);
        }
        return;
    }

    const uint gqa = p.num_q_heads / p.num_kv_heads;
    const uint hkv = hq / gqa;
    const ulong q_base = grain_offset_2d(row_out, p.q_stride, hq * D);
    const ulong bt_base = grain_offset_2d(b, p.max_pages_per_seq, 0u);
    const uint pt = p.page_tokens;

    const float k_sc_global = (KvMode == 0) ? 1.0f : ((KvMode == 2 && !(p.k_scale > 0.0f)) ? 1.0f : p.k_scale);
    const float v_sc_global = (KvMode == 0) ? 1.0f : ((KvMode == 2 && !(p.v_scale > 0.0f)) ? 1.0f : p.v_scale);
    const float scale_log2 = p.sm_scale * GRAIN_LOG2E * k_sc_global;

    // 4 simdgroups split [k_start, k_end) 4-ways, then merge in 4 KiB TG scratch.
    const uint span = k_end - k_start;
    const uint sg_chunk = grain_div_ceil_u32(span, 4u);
    const uint sg_start = k_start + simd_id * sg_chunk;
    const uint sg_end = min(k_end, sg_start + sg_chunk);

    const device bfloat* K_bf16 = reinterpret_cast<device const bfloat*>(K_cache_raw);
    const device bfloat* V_bf16 = reinterpret_cast<device const bfloat*>(V_cache_raw);
    const ulong tok_stride_elems = ulong(p.num_kv_heads) * ulong(D);
    const uint data_bytes = D >> 1u;
    const uint head_bytes = grain_4o6kv_head_bytes(D);
    const ulong tok_stride_4o6 = ulong(p.num_kv_heads) * ulong(head_bytes);

    if (D <= 64u) {
        // D <= 64 (GPT-OSS D=64): 32 lanes x 2 elems/lane = 100% SIMD utilization!
        const uint d0 = lane * 2u;
        const bool active_lane = (d0 < D);
        const uint scale_off_4o6 = data_bytes + (lane >> 3u);

        float2 q_reg = float2(0.0f);
        if (d0 + 1u < D) {
            q_reg = float2(float(Q[q_base + d0]), float(Q[q_base + d0 + 1u]));
        } else if (d0 < D) {
            q_reg.x = float(Q[q_base + d0]);
        }

        float m_max = -INFINITY;
        float l_sum = 0.0f;
        float2 o_acc = float2(0.0f);

        if (sg_start < sg_end) {
            const uint page_start = sg_start / pt;
            const uint page_end = (sg_end - 1u) / pt;
            for (uint page_idx = page_start; page_idx <= page_end; ++page_idx) {
                const int phys_page = block_tables[bt_base + page_idx];
                if (phys_page < 0 || uint(phys_page) >= p.num_pages) {
                    continue;
                }
                const uint page_tok_base = page_idx * pt;
                const uint off_start = (page_idx == page_start) ? (sg_start - page_tok_base) : 0u;
                const uint off_end = (page_idx == page_end) ? (sg_end - page_tok_base) : pt;

                if constexpr (KvMode == 2) {
                    ulong rec_base = grain_4o6kv_record_base(
                        uint(phys_page), pt, off_start, p.num_kv_heads, hkv, D);
                    for (uint off = off_start; off < off_end; ++off, rec_base += tok_stride_4o6) {
                        float partial_dot = 0.0f;
                        if (active_lane) {
                            const device uchar* k_rec = K_cache_raw + rec_base;
                            const float k_sc = grain_fp8_e4m3_nonneg_to_float_x16384(k_rec[scale_off_4o6]);
                            partial_dot = dot(q_reg, grain_fp4_2_scaled_f32(uint(k_rec[lane]))) * k_sc;
                        }
                        const float score_log2 = simd_sum(partial_dot) * scale_log2;

                        const float m_new = max(m_max, score_log2);
                        const float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - m_new);
                        const float p_val = exp2(score_log2 - m_new);
                        l_sum = fma(l_sum, alpha, p_val);

                        if (active_lane) {
                            const device uchar* v_rec = V_cache_raw + rec_base;
                            const float p_vs = p_val * grain_fp8_e4m3_nonneg_to_float_x16384(v_rec[scale_off_4o6]);
                            o_acc = fma(o_acc, float2(alpha), float2(p_vs) * grain_fp4_2_scaled_f32(uint(v_rec[lane])));
                        }
                        m_max = m_new;
                    }
                } else {
                    ulong kv_base = (((ulong(uint(phys_page)) * ulong(pt) + ulong(off_start))
                                      * ulong(p.num_kv_heads)) + ulong(hkv)) * ulong(D);
                    for (uint off = off_start; off < off_end; ++off, kv_base += tok_stride_elems) {
                        float2 k_reg = float2(0.0f);
                        float2 v_reg = float2(0.0f);
                        if constexpr (KvMode == 1) {
                            if (d0 + 1u < D) {
                                k_reg = float2(grain_fp8_e4m3_finite_to_float(K_cache_raw[kv_base + d0]),
                                               grain_fp8_e4m3_finite_to_float(K_cache_raw[kv_base + d0 + 1u]));
                                v_reg = float2(grain_fp8_e4m3_finite_to_float(V_cache_raw[kv_base + d0]),
                                               grain_fp8_e4m3_finite_to_float(V_cache_raw[kv_base + d0 + 1u]));
                            } else if (d0 < D) {
                                k_reg.x = grain_fp8_e4m3_finite_to_float(K_cache_raw[kv_base + d0]);
                                v_reg.x = grain_fp8_e4m3_finite_to_float(V_cache_raw[kv_base + d0]);
                            }
                        } else {
                            if (d0 + 1u < D) {
                                k_reg = float2(float(K_bf16[kv_base + d0]), float(K_bf16[kv_base + d0 + 1u]));
                                v_reg = float2(float(V_bf16[kv_base + d0]), float(V_bf16[kv_base + d0 + 1u]));
                            } else if (d0 < D) {
                                k_reg.x = float(K_bf16[kv_base + d0]);
                                v_reg.x = float(V_bf16[kv_base + d0]);
                            }
                        }
                        const float score_log2 = simd_sum(dot(q_reg, k_reg)) * scale_log2;
                        const float m_new = max(m_max, score_log2);
                        const float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - m_new);
                        const float p_val = exp2(score_log2 - m_new);
                        l_sum = fma(l_sum, alpha, p_val);
                        o_acc = fma(o_acc, float2(alpha), float2(p_val) * v_reg);
                        m_max = m_new;
                    }
                }
            }
        }

        // Write simdgroup partial into TG scratch
        const uint dst = simd_id * 64u + d0;
        if (d0 + 1u < D) {
            tg_o[dst]      = o_acc.x;
            tg_o[dst + 1u] = o_acc.y;
        } else if (d0 < D) {
            tg_o[dst]      = o_acc.x;
        }
        if (lane == 0u) {
            tg_m[simd_id] = m_max;
            tg_l[simd_id] = l_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
            float l_all = 0.0f;
            float2 o_all = float2(0.0f);
            if (isfinite(m_all)) {
                GRAIN_UNROLL_FULL
                for (uint s = 0u; s < 4u; ++s) {
                    const float ms = tg_m[s];
                    if (isfinite(ms)) {
                        const float w = exp2(ms - m_all);
                        l_all = fma(w, tg_l[s], l_all);
                        const uint src = s * 64u + d0;
                        if (d0 + 1u < D) {
                            o_all = fma(float2(w), float2(tg_o[src], tg_o[src + 1u]), o_all);
                        } else if (d0 < D) {
                            o_all.x = fma(w, tg_o[src], o_all.x);
                        }
                    }
                }
            }

            // Exact learned attention sink fold into softmax denominator ONLY (adds ZERO to o_all!)
            if (p.has_sinks != 0u) {
                const float sink_log2 = sinks[hq] * GRAIN_LOG2E;
                if (isfinite(m_all)) {
                    const float m_new = max(m_all, sink_log2);
                    const float alpha = exp2(m_all - m_new);
                    const float p_sink = exp2(sink_log2 - m_new);
                    l_all = fma(l_all, alpha, p_sink);
                    o_all *= alpha;
                    m_all = m_new;
                } else {
                    m_all = sink_log2;
                    l_all = 1.0f;
                    o_all = float2(0.0f);
                }
            }

            const float inv_l = (l_all > 0.0f) ? (v_sc_global / l_all) : 0.0f;
            o_all *= inv_l;
            if (d0 + 1u < D) {
                O[o_base + d0]      = bfloat(o_all.x);
                O[o_base + d0 + 1u] = bfloat(o_all.y);
            } else if (d0 < D) {
                O[o_base + d0]      = bfloat(o_all.x);
            }
        }
    } else if (D <= 128u) {
        // 64 < D <= 128 (Qwen3 D=128): 32 lanes x 4 elems/lane
        const uint d0 = lane * 4u;
        const bool active_lane = (d0 < D);
        const uint data_off_4o6 = lane * 2u;
        const uint scale_off_4o6 = data_bytes + (lane >> 2u);

        float4 q_reg = float4(0.0f);
        if (d0 + 3u < D) {
            q_reg = float4(float(Q[q_base + d0]), float(Q[q_base + d0 + 1u]),
                           float(Q[q_base + d0 + 2u]), float(Q[q_base + d0 + 3u]));
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                if (d0 + j < D) q_reg[j] = float(Q[q_base + d0 + j]);
            }
        }

        float m_max = -INFINITY;
        float l_sum = 0.0f;
        float4 o_acc = float4(0.0f);

        if (sg_start < sg_end) {
            const uint page_start = sg_start / pt;
            const uint page_end = (sg_end - 1u) / pt;
            for (uint page_idx = page_start; page_idx <= page_end; ++page_idx) {
                const int phys_page = block_tables[bt_base + page_idx];
                if (phys_page < 0 || uint(phys_page) >= p.num_pages) {
                    continue;
                }
                const uint page_tok_base = page_idx * pt;
                const uint off_start = (page_idx == page_start) ? (sg_start - page_tok_base) : 0u;
                const uint off_end = (page_idx == page_end) ? (sg_end - page_tok_base) : pt;

                if constexpr (KvMode == 2) {
                    ulong rec_base = grain_4o6kv_record_base(
                        uint(phys_page), pt, off_start, p.num_kv_heads, hkv, D);
                    for (uint off = off_start; off < off_end; ++off, rec_base += tok_stride_4o6) {
                        float partial_dot = 0.0f;
                        if (active_lane) {
                            const device uchar* k_rec = K_cache_raw + rec_base;
                            const uint k_u16 = uint(k_rec[data_off_4o6]) | (uint(k_rec[data_off_4o6 + 1u]) << 8u);
                            const float k_sc = grain_fp8_e4m3_nonneg_to_float_x16384(k_rec[scale_off_4o6]);
                            partial_dot = dot(q_reg, grain_fp4_4_scaled_f32(k_u16)) * k_sc;
                        }
                        const float score_log2 = simd_sum(partial_dot) * scale_log2;

                        const float m_new = max(m_max, score_log2);
                        const float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - m_new);
                        const float p_val = exp2(score_log2 - m_new);
                        l_sum = fma(l_sum, alpha, p_val);

                        if (active_lane) {
                            const device uchar* v_rec = V_cache_raw + rec_base;
                            const uint v_u16 = uint(v_rec[data_off_4o6]) | (uint(v_rec[data_off_4o6 + 1u]) << 8u);
                            const float p_vs = p_val * grain_fp8_e4m3_nonneg_to_float_x16384(v_rec[scale_off_4o6]);
                            o_acc = fma(o_acc, float4(alpha), float4(p_vs) * grain_fp4_4_scaled_f32(v_u16));
                        }
                        m_max = m_new;
                    }
                } else {
                    ulong kv_base = (((ulong(uint(phys_page)) * ulong(pt) + ulong(off_start))
                                      * ulong(p.num_kv_heads)) + ulong(hkv)) * ulong(D);
                    for (uint off = off_start; off < off_end; ++off, kv_base += tok_stride_elems) {
                        float4 k_reg = float4(0.0f);
                        float4 v_reg = float4(0.0f);
                        if constexpr (KvMode == 1) {
                            if (d0 + 3u < D) {
                                k_reg = float4(grain_fp8_e4m3_finite_to_float(K_cache_raw[kv_base + d0]),
                                               grain_fp8_e4m3_finite_to_float(K_cache_raw[kv_base + d0 + 1u]),
                                               grain_fp8_e4m3_finite_to_float(K_cache_raw[kv_base + d0 + 2u]),
                                               grain_fp8_e4m3_finite_to_float(K_cache_raw[kv_base + d0 + 3u]));
                                v_reg = float4(grain_fp8_e4m3_finite_to_float(V_cache_raw[kv_base + d0]),
                                               grain_fp8_e4m3_finite_to_float(V_cache_raw[kv_base + d0 + 1u]),
                                               grain_fp8_e4m3_finite_to_float(V_cache_raw[kv_base + d0 + 2u]),
                                               grain_fp8_e4m3_finite_to_float(V_cache_raw[kv_base + d0 + 3u]));
                            } else {
                                for (uint j = 0u; j < 4u; ++j) {
                                    if (d0 + j < D) {
                                        k_reg[j] = grain_fp8_e4m3_finite_to_float(K_cache_raw[kv_base + d0 + j]);
                                        v_reg[j] = grain_fp8_e4m3_finite_to_float(V_cache_raw[kv_base + d0 + j]);
                                    }
                                }
                            }
                        } else {
                            if (d0 + 3u < D) {
                                k_reg = float4(float(K_bf16[kv_base + d0]), float(K_bf16[kv_base + d0 + 1u]),
                                               float(K_bf16[kv_base + d0 + 2u]), float(K_bf16[kv_base + d0 + 3u]));
                                v_reg = float4(float(V_bf16[kv_base + d0]), float(V_bf16[kv_base + d0 + 1u]),
                                               float(V_bf16[kv_base + d0 + 2u]), float(V_bf16[kv_base + d0 + 3u]));
                            } else {
                                for (uint j = 0u; j < 4u; ++j) {
                                    if (d0 + j < D) {
                                        k_reg[j] = float(K_bf16[kv_base + d0 + j]);
                                        v_reg[j] = float(V_bf16[kv_base + d0 + j]);
                                    }
                                }
                            }
                        }
                        const float score_log2 = simd_sum(dot(q_reg, k_reg)) * scale_log2;
                        const float m_new = max(m_max, score_log2);
                        const float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - m_new);
                        const float p_val = exp2(score_log2 - m_new);
                        l_sum = fma(l_sum, alpha, p_val);
                        o_acc = fma(o_acc, float4(alpha), float4(p_val) * v_reg);
                        m_max = m_new;
                    }
                }
            }
        }

        const uint dst = simd_id * 128u + d0;
        for (uint j = 0u; j < 4u; ++j) {
            if (d0 + j < D) tg_o[dst + j] = o_acc[j];
        }
        if (lane == 0u) {
            tg_m[simd_id] = m_max;
            tg_l[simd_id] = l_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
            float l_all = 0.0f;
            float4 o_all = float4(0.0f);
            if (isfinite(m_all)) {
                GRAIN_UNROLL_FULL
                for (uint s = 0u; s < 4u; ++s) {
                    const float ms = tg_m[s];
                    if (isfinite(ms)) {
                        const float w = exp2(ms - m_all);
                        l_all = fma(w, tg_l[s], l_all);
                        const uint src = s * 128u + d0;
                        float4 os = float4(0.0f);
                        for (uint j = 0u; j < 4u; ++j) {
                            if (d0 + j < D) os[j] = tg_o[src + j];
                        }
                        o_all = fma(float4(w), os, o_all);
                    }
                }
            }

            if (p.has_sinks != 0u) {
                const float sink_log2 = sinks[hq] * GRAIN_LOG2E;
                if (isfinite(m_all)) {
                    const float m_new = max(m_all, sink_log2);
                    const float alpha = exp2(m_all - m_new);
                    const float p_sink = exp2(sink_log2 - m_new);
                    l_all = fma(l_all, alpha, p_sink);
                    o_all *= alpha;
                    m_all = m_new;
                } else {
                    m_all = sink_log2;
                    l_all = 1.0f;
                    o_all = float4(0.0f);
                }
            }

            const float inv_l = (l_all > 0.0f) ? (v_sc_global / l_all) : 0.0f;
            o_all *= inv_l;
            for (uint j = 0u; j < 4u; ++j) {
                if (d0 + j < D) O[o_base + d0 + j] = bfloat(o_all[j]);
            }
        }
    } else {
        // 128 < D <= 256 (Qwen4 QSA D=256): 32 lanes x 8 elems/lane
        const uint d0 = lane * 8u;
        const uint d1 = d0 + 4u;
        const bool active_lane = (d0 < D);
        const uint data_off_4o6 = lane * 4u;
        const uint scale_off_4o6 = data_bytes + (lane >> 1u);

        float4 q0 = float4(0.0f), q1 = float4(0.0f);
        if (d1 + 3u < D) {
            q0 = float4(float(Q[q_base + d0]), float(Q[q_base + d0 + 1u]),
                        float(Q[q_base + d0 + 2u]), float(Q[q_base + d0 + 3u]));
            q1 = float4(float(Q[q_base + d1]), float(Q[q_base + d1 + 1u]),
                        float(Q[q_base + d1 + 2u]), float(Q[q_base + d1 + 3u]));
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                if (d0 + j < D) q0[j] = float(Q[q_base + d0 + j]);
                if (d1 + j < D) q1[j] = float(Q[q_base + d1 + j]);
            }
        }

        float m_max = -INFINITY;
        float l_sum = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);

        if (sg_start < sg_end) {
            const uint page_start = sg_start / pt;
            const uint page_end = (sg_end - 1u) / pt;
            for (uint page_idx = page_start; page_idx <= page_end; ++page_idx) {
                const int phys_page = block_tables[bt_base + page_idx];
                if (phys_page < 0 || uint(phys_page) >= p.num_pages) {
                    continue;
                }
                const uint page_tok_base = page_idx * pt;
                const uint off_start = (page_idx == page_start) ? (sg_start - page_tok_base) : 0u;
                const uint off_end = (page_idx == page_end) ? (sg_end - page_tok_base) : pt;

                if constexpr (KvMode == 2) {
                    ulong rec_base = grain_4o6kv_record_base(
                        uint(phys_page), pt, off_start, p.num_kv_heads, hkv, D);
                    for (uint off = off_start; off < off_end; ++off, rec_base += tok_stride_4o6) {
                        float partial_dot = 0.0f;
                        if (active_lane) {
                            const device uchar* k_rec = K_cache_raw + rec_base;
                            const uint k_u32 = uint(k_rec[data_off_4o6]) |
                                               (uint(k_rec[data_off_4o6 + 1u]) << 8u) |
                                               (uint(k_rec[data_off_4o6 + 2u]) << 16u) |
                                               (uint(k_rec[data_off_4o6 + 3u]) << 24u);
                            const float k_sc = grain_fp8_e4m3_nonneg_to_float_x16384(k_rec[scale_off_4o6]);
                            partial_dot = (dot(q0, grain_fp4_4_scaled_f32(k_u32)) +
                                           dot(q1, grain_fp4_4_scaled_f32(k_u32 >> 16u))) * k_sc;
                        }
                        const float score_log2 = simd_sum(partial_dot) * scale_log2;

                        const float m_new = max(m_max, score_log2);
                        const float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - m_new);
                        const float p_val = exp2(score_log2 - m_new);
                        l_sum = fma(l_sum, alpha, p_val);

                        if (active_lane) {
                            const device uchar* v_rec = V_cache_raw + rec_base;
                            const uint v_u32 = uint(v_rec[data_off_4o6]) |
                                               (uint(v_rec[data_off_4o6 + 1u]) << 8u) |
                                               (uint(v_rec[data_off_4o6 + 2u]) << 16u) |
                                               (uint(v_rec[data_off_4o6 + 3u]) << 24u);
                            const float p_vs = p_val * grain_fp8_e4m3_nonneg_to_float_x16384(v_rec[scale_off_4o6]);
                            o0 = fma(o0, float4(alpha), float4(p_vs) * grain_fp4_4_scaled_f32(v_u32));
                            o1 = fma(o1, float4(alpha), float4(p_vs) * grain_fp4_4_scaled_f32(v_u32 >> 16u));
                        }
                        m_max = m_new;
                    }
                } else {
                    ulong kv_base = (((ulong(uint(phys_page)) * ulong(pt) + ulong(off_start))
                                      * ulong(p.num_kv_heads)) + ulong(hkv)) * ulong(D);
                    for (uint off = off_start; off < off_end; ++off, kv_base += tok_stride_elems) {
                        float4 k0 = float4(0.0f), k1 = float4(0.0f);
                        float4 v0 = float4(0.0f), v1 = float4(0.0f);
                        if constexpr (KvMode == 1) {
                            for (uint j = 0u; j < 4u; ++j) {
                                if (d0 + j < D) {
                                    k0[j] = grain_fp8_e4m3_finite_to_float(K_cache_raw[kv_base + d0 + j]);
                                    v0[j] = grain_fp8_e4m3_finite_to_float(V_cache_raw[kv_base + d0 + j]);
                                }
                                if (d1 + j < D) {
                                    k1[j] = grain_fp8_e4m3_finite_to_float(K_cache_raw[kv_base + d1 + j]);
                                    v1[j] = grain_fp8_e4m3_finite_to_float(V_cache_raw[kv_base + d1 + j]);
                                }
                            }
                        } else {
                            for (uint j = 0u; j < 4u; ++j) {
                                if (d0 + j < D) {
                                    k0[j] = float(K_bf16[kv_base + d0 + j]);
                                    v0[j] = float(V_bf16[kv_base + d0 + j]);
                                }
                                if (d1 + j < D) {
                                    k1[j] = float(K_bf16[kv_base + d1 + j]);
                                    v1[j] = float(V_bf16[kv_base + d1 + j]);
                                }
                            }
                        }
                        const float score_log2 = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale_log2;
                        const float m_new = max(m_max, score_log2);
                        const float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - m_new);
                        const float p_val = exp2(score_log2 - m_new);
                        l_sum = fma(l_sum, alpha, p_val);
                        o0 = fma(o0, float4(alpha), float4(p_val) * v0);
                        o1 = fma(o1, float4(alpha), float4(p_val) * v1);
                        m_max = m_new;
                    }
                }
            }
        }

        const uint dst = simd_id * 256u + d0;
        for (uint j = 0u; j < 4u; ++j) {
            if (d0 + j < D) tg_o[dst + j] = o0[j];
            if (d1 + j < D) tg_o[dst + 4u + j] = o1[j];
        }
        if (lane == 0u) {
            tg_m[simd_id] = m_max;
            tg_l[simd_id] = l_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
            float l_all = 0.0f;
            float4 o_all0 = float4(0.0f), o_all1 = float4(0.0f);
            if (isfinite(m_all)) {
                GRAIN_UNROLL_FULL
                for (uint s = 0u; s < 4u; ++s) {
                    const float ms = tg_m[s];
                    if (isfinite(ms)) {
                        const float w = exp2(ms - m_all);
                        l_all = fma(w, tg_l[s], l_all);
                        const uint src = s * 256u + d0;
                        float4 os0 = float4(0.0f), os1 = float4(0.0f);
                        for (uint j = 0u; j < 4u; ++j) {
                            if (d0 + j < D) os0[j] = tg_o[src + j];
                            if (d1 + j < D) os1[j] = tg_o[src + 4u + j];
                        }
                        o_all0 = fma(float4(w), os0, o_all0);
                        o_all1 = fma(float4(w), os1, o_all1);
                    }
                }
            }

            if (p.has_sinks != 0u) {
                const float sink_log2 = sinks[hq] * GRAIN_LOG2E;
                if (isfinite(m_all)) {
                    const float m_new = max(m_all, sink_log2);
                    const float alpha = exp2(m_all - m_new);
                    const float p_sink = exp2(sink_log2 - m_new);
                    l_all = fma(l_all, alpha, p_sink);
                    o_all0 *= alpha;
                    o_all1 *= alpha;
                    m_all = m_new;
                } else {
                    m_all = sink_log2;
                    l_all = 1.0f;
                    o_all0 = float4(0.0f);
                    o_all1 = float4(0.0f);
                }
            }

            const float inv_l = (l_all > 0.0f) ? (v_sc_global / l_all) : 0.0f;
            o_all0 *= inv_l;
            o_all1 *= inv_l;
            for (uint j = 0u; j < 4u; ++j) {
                if (d0 + j < D) O[o_base + d0 + j] = bfloat(o_all0[j]);
                if (d1 + j < D) O[o_base + d1 + j] = bfloat(o_all1[j]);
            }
        }
    }
}

// Sliding-Window + Learned Attention-Sink Paged Decode (M=1/seq, B>=1, D in {64, 128, 256}).
// Dispatch:
//   threadgroupsPerGrid   = (num_q_heads, B, 1)
//   threadsPerThreadgroup = (128, 1, 1)
template <int KvMode>
[[kernel]] void sliding_sink_decode_impl(
    device const bfloat* Q                      [[buffer(0)]],
    device const uchar* K_cache                 [[buffer(1)]],
    device const uchar* V_cache                 [[buffer(2)]],
    device const int* block_tables              [[buffer(3)]],
    device const int* seq_lens                  [[buffer(4)]],
    device const float* sinks                   [[buffer(5)]],
    device bfloat* O                            [[buffer(6)]],
    constant GrainSlidingSinkAttnParams& p      [[buffer(7)]],
    uint2 tgid                                  [[threadgroup_position_in_grid]],
    uint tid                                    [[thread_index_in_threadgroup]],
    uint simd_id                                [[simdgroup_index_in_threadgroup]],
    uint lane                                   [[thread_index_in_simdgroup]])
{
    const uint hq = tgid.x;
    const uint b = tgid.y;
    if (hq >= p.num_q_heads || b >= p.B) {
        return;
    }

    const int slen_i = seq_lens[b];
    const uint k_end = (slen_i > 0) ? uint(slen_i) : 0u;
    const uint k_start = (p.window_size > 0u && k_end > p.window_size) ? (k_end - p.window_size) : 0u;

    threadgroup float tg_o[4 * 256];
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];

    sliding_sink_core<KvMode>(
        b, b, hq, k_start, k_end,
        Q, K_cache, V_cache, block_tables, sinks, O, p,
        tg_o, tg_m, tg_l,
        tid, simd_id, lane);
}

// Sliding-Window + Learned Attention-Sink Ragged Paged Extend (M>=1, D in {64, 128, 256}).
// Dispatch:
//   threadgroupsPerGrid   = (num_q_heads, M, 1)
//   threadsPerThreadgroup = (128, 1, 1)
template <int KvMode>
[[kernel]] void sliding_sink_extend_impl(
    device const bfloat* Q                      [[buffer(0)]],
    device const uchar* K_cache                 [[buffer(1)]],
    device const uchar* V_cache                 [[buffer(2)]],
    device const int* block_tables              [[buffer(3)]],
    device const int* seq_lens                  [[buffer(4)]],
    device const int* req_idx                   [[buffer(5)]],
    device const int* q_pos                     [[buffer(6)]],
    device const float* sinks                   [[buffer(7)]],
    device bfloat* O                            [[buffer(8)]],
    constant GrainSlidingSinkAttnParams& p      [[buffer(9)]],
    uint2 tgid                                  [[threadgroup_position_in_grid]],
    uint tid                                    [[thread_index_in_threadgroup]],
    uint simd_id                                [[simdgroup_index_in_threadgroup]],
    uint lane                                   [[thread_index_in_simdgroup]])
{
    const uint hq = tgid.x;
    const uint row = tgid.y;
    if (hq >= p.num_q_heads || row >= p.M) {
        return;
    }

    const int req_i = req_idx[row];
    const int pos_i = q_pos[row];
    const bool valid = (req_i >= 0) && (uint(req_i) < p.B) && (pos_i >= 0);
    const int slen_i = valid ? seq_lens[uint(req_i)] : 0;
    const uint k_end = (valid && slen_i > 0) ? min(uint(pos_i) + 1u, uint(slen_i)) : 0u;
    const uint k_start = (p.window_size > 0u && k_end > p.window_size) ? (k_end - p.window_size) : 0u;
    const uint b = valid ? uint(req_i) : 0u;

    threadgroup float tg_o[4 * 256];
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];

    sliding_sink_core<KvMode>(
        row, b, hq, k_start, k_end,
        Q, K_cache, V_cache, block_tables, sinks, O, p,
        tg_o, tg_m, tg_l,
        tid, simd_id, lane);
}

template [[host_name("sliding_sink_decode_bf16")]] kernel void sliding_sink_decode_impl<0>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device const int*, device const float*, device bfloat*,
    constant GrainSlidingSinkAttnParams&, uint2, uint, uint, uint);
template [[host_name("sliding_sink_decode_fp8")]] kernel void sliding_sink_decode_impl<1>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device const int*, device const float*, device bfloat*,
    constant GrainSlidingSinkAttnParams&, uint2, uint, uint, uint);
template [[host_name("sliding_sink_decode_4o6")]] kernel void sliding_sink_decode_impl<2>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device const int*, device const float*, device bfloat*,
    constant GrainSlidingSinkAttnParams&, uint2, uint, uint, uint);

template [[host_name("sliding_sink_extend_bf16")]] kernel void sliding_sink_extend_impl<0>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device const int*, device const int*, device const int*,
    device const float*, device bfloat*,
    constant GrainSlidingSinkAttnParams&, uint2, uint, uint, uint);
template [[host_name("sliding_sink_extend_fp8")]] kernel void sliding_sink_extend_impl<1>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device const int*, device const int*, device const int*,
    device const float*, device bfloat*,
    constant GrainSlidingSinkAttnParams&, uint2, uint, uint, uint);
template [[host_name("sliding_sink_extend_4o6")]] kernel void sliding_sink_extend_impl<2>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device const int*, device const int*, device const int*,
    device const float*, device bfloat*,
    constant GrainSlidingSinkAttnParams&, uint2, uint, uint, uint);
