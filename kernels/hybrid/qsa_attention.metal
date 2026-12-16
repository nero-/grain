#include <metal_stdlib>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/hybrid_sidecar.h"

using namespace metal;

// QSA (Query-Sparse Attention) D=256 (and D=128) Indexed Paged Attention Kernels:
// - Supports dense causal mode (`top_k_pages == 0`, attending all logical pages covering
//   `[0, kv_limit)` via `block_tables[b, page_idx]`) AND sparse top-k indexed mode
//   (`top_k_pages > 0`, attending strictly `selected_pages[b, 0..top_k_pages)`, where each
//   valid entry is a logical page index resolved via `block_tables[b, logical_page]` and
//   clamped causally to `kv_limit`!).
// - Supports BF16 (`KvMode == 0`), FP8 E4M3 (`KvMode == 1`), and block-16 `4o6kv`
//   (`KvMode == 2`, zero-LUT FP16 bit-identity decode).
// - Fused QSA output sigmoid gate (`#206`): when `has_output_gate != 0`, multiplies
//   normalized attention output `O` by `sigmoid(gate_in)` in FP32 before BF16 store.
// - Inactive/empty rows cleanly write `bfloat(0.0f)` to `O` to defeat poisoned buffers.

GRAIN_INLINE float qsa_sigmoid(float x) {
    const float neg_x = -x;
    return (neg_x > 88.0f) ? 0.0f : (1.0f / (1.0f + exp(neg_x)));
}

// Fast register-clean D=256 inner page-span accumulator (ZERO lambdas, ZERO inner D checks!).
template <int KvMode>
GRAIN_INLINE void qsa_accum_span_d256_exact(
    int phys_page,
    uint off_start,
    uint off_end,
    uint pt,
    uint num_kv_heads,
    uint hkv,
    uint num_pages,
    ulong tok_stride_elems,
    ulong tok_stride_4o6,
    uint d0,
    uint d1,
    uint data_off_4o6,
    uint scale_off_4o6,
    float scale_log2,
    float4 q0,
    float4 q1,
    device const uchar* K_cache_raw,
    device const uchar* V_cache_raw,
    thread float& m_max,
    thread float& l_sum,
    thread float4& o0,
    thread float4& o1)
{
    if (phys_page < 0 || uint(phys_page) >= num_pages || off_start >= off_end) {
        return;
    }

    if constexpr (KvMode == 2) {
        ulong rec_base = grain_4o6kv_record_base(
            uint(phys_page), pt, off_start, num_kv_heads, hkv, 256u);
        for (uint off = off_start; off < off_end; ++off, rec_base += tok_stride_4o6) {
            const device uchar* k_rec = K_cache_raw + rec_base;
            const uint k_u32 = *reinterpret_cast<device const uint*>(k_rec + data_off_4o6);
            const float k_sc = grain_fp8_e4m3_nonneg_to_float_x16384(k_rec[scale_off_4o6]);
            const float partial_dot =
                (dot(q0, grain_fp4_4_scaled_f32(k_u32)) +
                 dot(q1, grain_fp4_4_scaled_f32(k_u32 >> 16u))) * k_sc;
            const float score_log2 = simd_sum(partial_dot) * scale_log2;

            const device uchar* v_rec = V_cache_raw + rec_base;
            const uint v_u32 = *reinterpret_cast<device const uint*>(v_rec + data_off_4o6);
            const float v_sc = grain_fp8_e4m3_nonneg_to_float_x16384(v_rec[scale_off_4o6]);
            const float4 va = grain_fp4_4_scaled_f32(v_u32);
            const float4 vb = grain_fp4_4_scaled_f32(v_u32 >> 16u);

            if (score_log2 > m_max) {
                const float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - score_log2);
                m_max = score_log2;
                l_sum = fma(l_sum, alpha, 1.0f);
                o0 = fma(o0, float4(alpha), float4(v_sc) * va);
                o1 = fma(o1, float4(alpha), float4(v_sc) * vb);
            } else {
                const float p_val = exp2(score_log2 - m_max);
                l_sum += p_val;
                const float p_vs = p_val * v_sc;
                o0 = fma(float4(p_vs), va, o0);
                o1 = fma(float4(p_vs), vb, o1);
            }
        }
    } else if constexpr (KvMode == 1) {
        ulong kv_base = (((ulong(uint(phys_page)) * ulong(pt) + ulong(off_start))
                          * ulong(num_kv_heads)) + ulong(hkv)) * 256ull;
        for (uint off = off_start; off < off_end; ++off, kv_base += tok_stride_elems) {
            const uchar4 kr0 = *reinterpret_cast<device const uchar4*>(K_cache_raw + kv_base + d0);
            const uchar4 kr1 = *reinterpret_cast<device const uchar4*>(K_cache_raw + kv_base + d1);
            const float4 k0 = float4(grain_fp8_e4m3_finite_to_float(kr0.x),
                                     grain_fp8_e4m3_finite_to_float(kr0.y),
                                     grain_fp8_e4m3_finite_to_float(kr0.z),
                                     grain_fp8_e4m3_finite_to_float(kr0.w));
            const float4 k1 = float4(grain_fp8_e4m3_finite_to_float(kr1.x),
                                     grain_fp8_e4m3_finite_to_float(kr1.y),
                                     grain_fp8_e4m3_finite_to_float(kr1.z),
                                     grain_fp8_e4m3_finite_to_float(kr1.w));
            const float score_log2 = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale_log2;

            const uchar4 vr0 = *reinterpret_cast<device const uchar4*>(V_cache_raw + kv_base + d0);
            const uchar4 vr1 = *reinterpret_cast<device const uchar4*>(V_cache_raw + kv_base + d1);
            const float4 v0 = float4(grain_fp8_e4m3_finite_to_float(vr0.x),
                                     grain_fp8_e4m3_finite_to_float(vr0.y),
                                     grain_fp8_e4m3_finite_to_float(vr0.z),
                                     grain_fp8_e4m3_finite_to_float(vr0.w));
            const float4 v1 = float4(grain_fp8_e4m3_finite_to_float(vr1.x),
                                     grain_fp8_e4m3_finite_to_float(vr1.y),
                                     grain_fp8_e4m3_finite_to_float(vr1.z),
                                     grain_fp8_e4m3_finite_to_float(vr1.w));

            if (score_log2 > m_max) {
                const float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - score_log2);
                m_max = score_log2;
                l_sum = fma(l_sum, alpha, 1.0f);
                o0 = fma(o0, float4(alpha), v0);
                o1 = fma(o1, float4(alpha), v1);
            } else {
                const float p_val = exp2(score_log2 - m_max);
                l_sum += p_val;
                o0 = fma(float4(p_val), v0, o0);
                o1 = fma(float4(p_val), v1, o1);
            }
        }
    } else {
        const device bfloat* K_bf16 = reinterpret_cast<device const bfloat*>(K_cache_raw);
        const device bfloat* V_bf16 = reinterpret_cast<device const bfloat*>(V_cache_raw);
        ulong kv_base = (((ulong(uint(phys_page)) * ulong(pt) + ulong(off_start))
                          * ulong(num_kv_heads)) + ulong(hkv)) * 256ull;
        for (uint off = off_start; off < off_end; ++off, kv_base += tok_stride_elems) {
            const float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(K_bf16 + kv_base + d0));
            const float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(K_bf16 + kv_base + d1));
            const float score_log2 = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale_log2;

            const float4 v0 = float4(*reinterpret_cast<device const bfloat4*>(V_bf16 + kv_base + d0));
            const float4 v1 = float4(*reinterpret_cast<device const bfloat4*>(V_bf16 + kv_base + d1));

            if (score_log2 > m_max) {
                const float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - score_log2);
                m_max = score_log2;
                l_sum = fma(l_sum, alpha, 1.0f);
                o0 = fma(o0, float4(alpha), v0);
                o1 = fma(o1, float4(alpha), v1);
            } else {
                const float p_val = exp2(score_log2 - m_max);
                l_sum += p_val;
                o0 = fma(float4(p_val), v0, o0);
                o1 = fma(float4(p_val), v1, o1);
            }
        }
    }
}

template <int KvMode>
GRAIN_INLINE void qsa_accum_span_d128(
    int phys_page,
    uint off_start,
    uint off_end,
    uint D,
    uint pt,
    uint num_kv_heads,
    uint hkv,
    uint num_pages,
    ulong tok_stride_elems,
    ulong tok_stride_4o6,
    uint d0,
    bool active_lane,
    uint data_off_4o6,
    uint scale_off_4o6,
    float scale_log2,
    float4 q_reg,
    device const uchar* K_cache_raw,
    device const uchar* V_cache_raw,
    thread float& m_max,
    thread float& l_sum,
    thread float4& o_acc)
{
    if (phys_page < 0 || uint(phys_page) >= num_pages || off_start >= off_end) {
        return;
    }

    if constexpr (KvMode == 2) {
        ulong rec_base = grain_4o6kv_record_base(
            uint(phys_page), pt, off_start, num_kv_heads, hkv, D);
        for (uint off = off_start; off < off_end; ++off, rec_base += tok_stride_4o6) {
            float partial_dot = 0.0f;
            if (active_lane) {
                const device uchar* k_rec = K_cache_raw + rec_base;
                const uint k_u16 = (D == 128u)
                    ? uint(*reinterpret_cast<device const ushort*>(k_rec + data_off_4o6))
                    : (uint(k_rec[data_off_4o6]) | (uint(k_rec[data_off_4o6 + 1u]) << 8u));
                const float k_sc = grain_fp8_e4m3_nonneg_to_float_x16384(k_rec[scale_off_4o6]);
                partial_dot = dot(q_reg, grain_fp4_4_scaled_f32(k_u16)) * k_sc;
            }
            const float score_log2 = simd_sum(partial_dot) * scale_log2;

            float4 v_s = float4(0.0f);
            float v_sc = 0.0f;
            if (active_lane) {
                const device uchar* v_rec = V_cache_raw + rec_base;
                const uint v_u16 = (D == 128u)
                    ? uint(*reinterpret_cast<device const ushort*>(v_rec + data_off_4o6))
                    : (uint(v_rec[data_off_4o6]) | (uint(v_rec[data_off_4o6 + 1u]) << 8u));
                v_s = grain_fp4_4_scaled_f32(v_u16);
                v_sc = grain_fp8_e4m3_nonneg_to_float_x16384(v_rec[scale_off_4o6]);
            }

            if (score_log2 > m_max) {
                const float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - score_log2);
                m_max = score_log2;
                l_sum = fma(l_sum, alpha, 1.0f);
                o_acc = fma(o_acc, float4(alpha), float4(v_sc) * v_s);
            } else {
                const float p_val = exp2(score_log2 - m_max);
                l_sum += p_val;
                o_acc = fma(float4(p_val * v_sc), v_s, o_acc);
            }
        }
    } else {
        const device bfloat* K_bf16 = reinterpret_cast<device const bfloat*>(K_cache_raw);
        const device bfloat* V_bf16 = reinterpret_cast<device const bfloat*>(V_cache_raw);
        ulong kv_base = (((ulong(uint(phys_page)) * ulong(pt) + ulong(off_start))
                          * ulong(num_kv_heads)) + ulong(hkv)) * ulong(D);
        for (uint off = off_start; off < off_end; ++off, kv_base += tok_stride_elems) {
            float4 k_reg = float4(0.0f);
            float4 v_reg = float4(0.0f);
            if constexpr (KvMode == 1) {
                GRAIN_UNROLL_FULL
                for (uint j = 0u; j < 4u; ++j) {
                    if (d0 + j < D) {
                        k_reg[j] = grain_fp8_e4m3_finite_to_float(K_cache_raw[kv_base + d0 + j]);
                        v_reg[j] = grain_fp8_e4m3_finite_to_float(V_cache_raw[kv_base + d0 + j]);
                    }
                }
            } else {
                if (d0 + 3u < D && ((kv_base & 3ull) == 0ull)) {
                    k_reg = float4(*reinterpret_cast<device const bfloat4*>(K_bf16 + kv_base + d0));
                    v_reg = float4(*reinterpret_cast<device const bfloat4*>(V_bf16 + kv_base + d0));
                } else {
                    GRAIN_UNROLL_FULL
                    for (uint j = 0u; j < 4u; ++j) {
                        if (d0 + j < D) {
                            k_reg[j] = float(K_bf16[kv_base + d0 + j]);
                            v_reg[j] = float(V_bf16[kv_base + d0 + j]);
                        }
                    }
                }
            }
            const float score_log2 = simd_sum(dot(q_reg, k_reg)) * scale_log2;
            if (score_log2 > m_max) {
                const float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - score_log2);
                m_max = score_log2;
                l_sum = fma(l_sum, alpha, 1.0f);
                o_acc = fma(o_acc, float4(alpha), v_reg);
            } else {
                const float p_val = exp2(score_log2 - m_max);
                l_sum += p_val;
                o_acc = fma(float4(p_val), v_reg, o_acc);
            }
        }
    }
}

template <int KvMode>
GRAIN_INLINE void qsa_core_d128(
    uint row_out,
    uint b,
    uint hq,
    uint kv_limit,
    device const bfloat* Q,
    device const uchar* K_cache_raw,
    device const uchar* V_cache_raw,
    device const int* block_tables,
    device const int* selected_pages,
    device const bfloat* gate_in,
    device bfloat* O,
    constant GrainQsaAttnParams& p,
    threadgroup float* tg_o,
    threadgroup float* tg_m,
    threadgroup float* tg_l,
    uint simd_id,
    uint lane)
{
    const uint D = p.head_dim;
    const uint gqa = p.num_q_heads / p.num_kv_heads;
    const uint hkv = hq / gqa;
    const ulong q_base = grain_offset_2d(row_out, p.q_stride, hq * D);
    const ulong o_base = grain_offset_2d(row_out, p.o_stride, hq * D);
    const ulong bt_base = grain_offset_2d(b, p.max_pages_per_seq, 0u);
    const uint pt = p.page_tokens;

    const float k_sc_global = (KvMode == 0) ? 1.0f : ((KvMode == 2 && !(p.k_scale > 0.0f)) ? 1.0f : p.k_scale);
    const float v_sc_global = (KvMode == 0) ? 1.0f : ((KvMode == 2 && !(p.v_scale > 0.0f)) ? 1.0f : p.v_scale);
    const float scale_log2 = p.sm_scale * GRAIN_LOG2E * k_sc_global;

    const ulong tok_stride_elems = ulong(p.num_kv_heads) * ulong(D);
    const uint data_bytes = D >> 1u;
    const uint head_bytes = grain_4o6kv_head_bytes(D);
    const ulong tok_stride_4o6 = ulong(p.num_kv_heads) * ulong(head_bytes);

    const uint d0 = lane * 4u;
    const bool active_lane = (d0 < D);
    const uint data_off_4o6 = lane * 2u;
    const uint scale_off_4o6 = data_bytes + (lane >> 2u);

    float4 q_reg = float4(0.0f);
    if (d0 + 3u < D && ((q_base & 3ull) == 0ull)) {
        q_reg = float4(*reinterpret_cast<device const bfloat4*>(Q + q_base + d0));
    } else {
        GRAIN_UNROLL_FULL
        for (uint j = 0u; j < 4u; ++j) {
            if (d0 + j < D) q_reg[j] = float(Q[q_base + d0 + j]);
        }
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 o_acc = float4(0.0f);

    if (p.top_k_pages == 0u) {
        const uint sg_chunk = grain_div_ceil_u32(kv_limit, 4u);
        const uint sg_start = simd_id * sg_chunk;
        const uint sg_end = min(kv_limit, sg_start + sg_chunk);
        if (sg_start < sg_end) {
            const uint page_start = sg_start / pt;
            const uint page_end = (sg_end - 1u) / pt;
            for (uint page_idx = page_start; page_idx <= page_end; ++page_idx) {
                if (page_idx >= p.max_pages_per_seq) break;
                const uint page_tok_base = page_idx * pt;
                const uint off_start = (page_idx == page_start) ? (sg_start - page_tok_base) : 0u;
                const uint off_end = (page_idx == page_end) ? (sg_end - page_tok_base) : pt;
                qsa_accum_span_d128<KvMode>(
                    block_tables[bt_base + page_idx], off_start, off_end,
                    D, pt, p.num_kv_heads, hkv, p.num_pages,
                    tok_stride_elems, tok_stride_4o6, d0, active_lane,
                    data_off_4o6, scale_off_4o6, scale_log2, q_reg,
                    K_cache_raw, V_cache_raw, m_max, l_sum, o_acc);
            }
        }
    } else {
        const ulong sel_base = grain_offset_2d(b, p.top_k_pages, 0u);
        for (uint k = simd_id; k < p.top_k_pages; k += 4u) {
            const int logical_page = selected_pages[sel_base + k];
            if (logical_page < 0 || uint(logical_page) >= p.max_pages_per_seq) {
                continue;
            }
            const uint tok_base = uint(logical_page) * pt;
            if (tok_base >= kv_limit) {
                continue;
            }
            const uint off_end = min(pt, kv_limit - tok_base);
            qsa_accum_span_d128<KvMode>(
                block_tables[bt_base + uint(logical_page)], 0u, off_end,
                D, pt, p.num_kv_heads, hkv, p.num_pages,
                tok_stride_elems, tok_stride_4o6, d0, active_lane,
                data_off_4o6, scale_off_4o6, scale_log2, q_reg,
                K_cache_raw, V_cache_raw, m_max, l_sum, o_acc);
        }
    }

    const uint dst = simd_id * 128u + d0;
    GRAIN_UNROLL_FULL
    for (uint j = 0u; j < 4u; ++j) {
        if (d0 + j < D) tg_o[dst + j] = o_acc[j];
    }
    if (lane == 0u) {
        tg_m[simd_id] = m_max;
        tg_l[simd_id] = l_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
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
                    GRAIN_UNROLL_FULL
                    for (uint j = 0u; j < 4u; ++j) {
                        if (d0 + j < D) os[j] = tg_o[src + j];
                    }
                    o_all = fma(float4(w), os, o_all);
                }
            }
        }
        const float inv_l = (l_all > 0.0f) ? (v_sc_global / l_all) : 0.0f;
        o_all *= inv_l;

        if (p.has_output_gate != 0u) {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (d0 + j < D) {
                    o_all[j] *= qsa_sigmoid(float(gate_in[o_base + d0 + j]));
                }
            }
        }
        GRAIN_UNROLL_FULL
        for (uint j = 0u; j < 4u; ++j) {
            if (d0 + j < D) {
                O[o_base + d0 + j] = bfloat(o_all[j]);
            }
        }
    }
}

template <int KvMode>
GRAIN_INLINE void qsa_core_d256(
    uint row_out,
    uint b,
    uint hq,
    uint kv_limit,
    device const bfloat* Q,
    device const uchar* K_cache_raw,
    device const uchar* V_cache_raw,
    device const int* block_tables,
    device const int* selected_pages,
    device const bfloat* gate_in,
    device bfloat* O,
    constant GrainQsaAttnParams& p,
    threadgroup float* tg_o,
    threadgroup float* tg_m,
    threadgroup float* tg_l,
    uint simd_id,
    uint lane)
{
    const uint gqa = p.num_q_heads / p.num_kv_heads;
    const uint hkv = hq / gqa;
    const ulong q_base = grain_offset_2d(row_out, p.q_stride, hq * 256u);
    const ulong o_base = grain_offset_2d(row_out, p.o_stride, hq * 256u);
    const ulong bt_base = grain_offset_2d(b, p.max_pages_per_seq, 0u);
    const uint pt = p.page_tokens;

    const float k_sc_global = (KvMode == 0) ? 1.0f : ((KvMode == 2 && !(p.k_scale > 0.0f)) ? 1.0f : p.k_scale);
    const float v_sc_global = (KvMode == 0) ? 1.0f : ((KvMode == 2 && !(p.v_scale > 0.0f)) ? 1.0f : p.v_scale);
    const float scale_log2 = p.sm_scale * GRAIN_LOG2E * k_sc_global;

    const ulong tok_stride_elems = ulong(p.num_kv_heads) * 256ull;
    const ulong tok_stride_4o6 = ulong(p.num_kv_heads) * 144ull;

    const uint d0 = lane * 8u;
    const uint d1 = d0 + 4u;
    const uint data_off_4o6 = lane * 4u;
    const uint scale_off_4o6 = 128u + (lane >> 1u);

    float4 q0 = float4(0.0f), q1 = float4(0.0f);
    if ((q_base & 3ull) == 0ull) {
        q0 = float4(*reinterpret_cast<device const bfloat4*>(Q + q_base + d0));
        q1 = float4(*reinterpret_cast<device const bfloat4*>(Q + q_base + d1));
    } else {
        GRAIN_UNROLL_FULL
        for (uint j = 0u; j < 4u; ++j) {
            q0[j] = float(Q[q_base + d0 + j]);
            q1[j] = float(Q[q_base + d1 + j]);
        }
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    if (p.top_k_pages == 0u) {
        const uint sg_chunk = grain_div_ceil_u32(kv_limit, 4u);
        const uint sg_start = simd_id * sg_chunk;
        const uint sg_end = min(kv_limit, sg_start + sg_chunk);
        if (sg_start < sg_end) {
            const uint page_start = sg_start / pt;
            const uint page_end = (sg_end - 1u) / pt;
            for (uint page_idx = page_start; page_idx <= page_end; ++page_idx) {
                if (page_idx >= p.max_pages_per_seq) break;
                const uint page_tok_base = page_idx * pt;
                const uint off_start = (page_idx == page_start) ? (sg_start - page_tok_base) : 0u;
                const uint off_end = (page_idx == page_end) ? (sg_end - page_tok_base) : pt;
                qsa_accum_span_d256_exact<KvMode>(
                    block_tables[bt_base + page_idx], off_start, off_end,
                    pt, p.num_kv_heads, hkv, p.num_pages,
                    tok_stride_elems, tok_stride_4o6, d0, d1,
                    data_off_4o6, scale_off_4o6, scale_log2, q0, q1,
                    K_cache_raw, V_cache_raw, m_max, l_sum, o0, o1);
            }
        }
    } else {
        const ulong sel_base = grain_offset_2d(b, p.top_k_pages, 0u);
        for (uint k = simd_id; k < p.top_k_pages; k += 4u) {
            const int logical_page = selected_pages[sel_base + k];
            if (logical_page < 0 || uint(logical_page) >= p.max_pages_per_seq) {
                continue;
            }
            const uint tok_base = uint(logical_page) * pt;
            if (tok_base >= kv_limit) {
                continue;
            }
            const uint off_end = min(pt, kv_limit - tok_base);
            qsa_accum_span_d256_exact<KvMode>(
                block_tables[bt_base + uint(logical_page)], 0u, off_end,
                pt, p.num_kv_heads, hkv, p.num_pages,
                tok_stride_elems, tok_stride_4o6, d0, d1,
                data_off_4o6, scale_off_4o6, scale_log2, q0, q1,
                K_cache_raw, V_cache_raw, m_max, l_sum, o0, o1);
        }
    }

    const uint dst = simd_id * 256u + d0;
    tg_o[dst]      = o0.x; tg_o[dst + 1u] = o0.y; tg_o[dst + 2u] = o0.z; tg_o[dst + 3u] = o0.w;
    tg_o[dst + 4u] = o1.x; tg_o[dst + 5u] = o1.y; tg_o[dst + 6u] = o1.z; tg_o[dst + 7u] = o1.w;
    if (lane == 0u) {
        tg_m[simd_id] = m_max;
        tg_l[simd_id] = l_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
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
                    const float4 os0 = float4(tg_o[src], tg_o[src + 1u], tg_o[src + 2u], tg_o[src + 3u]);
                    const float4 os1 = float4(tg_o[src + 4u], tg_o[src + 5u], tg_o[src + 6u], tg_o[src + 7u]);
                    o_all0 = fma(float4(w), os0, o_all0);
                    o_all1 = fma(float4(w), os1, o_all1);
                }
            }
        }
        const float inv_l = (l_all > 0.0f) ? (v_sc_global / l_all) : 0.0f;
        o_all0 *= inv_l;
        o_all1 *= inv_l;

        if (p.has_output_gate != 0u) {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                o_all0[j] *= qsa_sigmoid(float(gate_in[o_base + d0 + j]));
                o_all1[j] *= qsa_sigmoid(float(gate_in[o_base + d1 + j]));
            }
        }
        O[o_base + d0]      = bfloat(o_all0.x);
        O[o_base + d0 + 1u] = bfloat(o_all0.y);
        O[o_base + d0 + 2u] = bfloat(o_all0.z);
        O[o_base + d0 + 3u] = bfloat(o_all0.w);
        O[o_base + d1]      = bfloat(o_all1.x);
        O[o_base + d1 + 1u] = bfloat(o_all1.y);
        O[o_base + d1 + 2u] = bfloat(o_all1.z);
        O[o_base + d1 + 3u] = bfloat(o_all1.w);
    }
}

template <int KvMode>
GRAIN_INLINE void qsa_dispatch_core(
    uint row_out,
    uint b,
    uint hq,
    uint kv_limit,
    device const bfloat* Q,
    device const uchar* K_cache_raw,
    device const uchar* V_cache_raw,
    device const int* block_tables,
    device const int* selected_pages,
    device const bfloat* gate_in,
    device bfloat* O,
    constant GrainQsaAttnParams& p,
    threadgroup float* tg_o,
    threadgroup float* tg_m,
    threadgroup float* tg_l,
    uint tid,
    uint simd_id,
    uint lane)
{
    const uint D = p.head_dim;
    if (kv_limit == 0u || D == 0u || D > 256u || p.num_kv_heads == 0u || p.page_tokens == 0u ||
        (KvMode == 2 && (D & 15u) != 0u)) {
        const ulong o_base = grain_offset_2d(row_out, p.o_stride, hq * D);
        for (uint d = tid; d < D; d += 128u) {
            O[o_base + d] = bfloat(0.0f);
        }
        return;
    }

    if (D == 256u) {
        qsa_core_d256<KvMode>(
            row_out, b, hq, kv_limit, Q, K_cache_raw, V_cache_raw,
            block_tables, selected_pages, gate_in, O, p,
            tg_o, tg_m, tg_l, simd_id, lane);
    } else if (D <= 128u) {
        qsa_core_d128<KvMode>(
            row_out, b, hq, kv_limit, Q, K_cache_raw, V_cache_raw,
            block_tables, selected_pages, gate_in, O, p,
            tg_o, tg_m, tg_l, simd_id, lane);
    } else {
        // General 128 < D < 256 fallback (lane owns d0=lane*8, d1=lane*8+4 with bounds guards)
        const uint gqa = p.num_q_heads / p.num_kv_heads;
        const uint hkv = hq / gqa;
        const ulong q_base = grain_offset_2d(row_out, p.q_stride, hq * D);
        const ulong o_base = grain_offset_2d(row_out, p.o_stride, hq * D);
        const ulong bt_base = grain_offset_2d(b, p.max_pages_per_seq, 0u);
        const uint pt = p.page_tokens;
        const float k_sc_global = (KvMode == 0) ? 1.0f : ((KvMode == 2 && !(p.k_scale > 0.0f)) ? 1.0f : p.k_scale);
        const float v_sc_global = (KvMode == 0) ? 1.0f : ((KvMode == 2 && !(p.v_scale > 0.0f)) ? 1.0f : p.v_scale);
        const float scale_log2 = p.sm_scale * GRAIN_LOG2E * k_sc_global;
        const uint d0 = lane * 8u;
        const uint d1 = d0 + 4u;
        const bool active_lane = (d0 < D);
        const uint data_bytes = D >> 1u;
        const uint data_off_4o6 = lane * 4u;
        const uint scale_off_4o6 = data_bytes + (lane >> 1u);
        const ulong tok_stride_elems = ulong(p.num_kv_heads) * ulong(D);
        const ulong tok_stride_4o6 = ulong(p.num_kv_heads) * ulong(grain_4o6kv_head_bytes(D));
        const device bfloat* K_bf16 = reinterpret_cast<device const bfloat*>(K_cache_raw);
        const device bfloat* V_bf16 = reinterpret_cast<device const bfloat*>(V_cache_raw);

        float4 q0 = float4(0.0f), q1 = float4(0.0f);
        GRAIN_UNROLL_FULL
        for (uint j = 0u; j < 4u; ++j) {
            if (d0 + j < D) q0[j] = float(Q[q_base + d0 + j]);
            if (d1 + j < D) q1[j] = float(Q[q_base + d1 + j]);
        }
        float m_max = -INFINITY;
        float l_sum = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);

        const uint num_iters = (p.top_k_pages == 0u) ? grain_div_ceil_u32(kv_limit, pt) : p.top_k_pages;
        const ulong sel_base = grain_offset_2d(b, p.top_k_pages, 0u);
        for (uint k = simd_id; k < num_iters; k += 4u) {
            const int lp = (p.top_k_pages == 0u) ? int(k) : selected_pages[sel_base + k];
            if (lp < 0 || uint(lp) >= p.max_pages_per_seq) continue;
            const uint tok_base = uint(lp) * pt;
            if (tok_base >= kv_limit) continue;
            const uint off_end = min(pt, kv_limit - tok_base);
            const int phys_page = block_tables[bt_base + uint(lp)];
            if (phys_page < 0 || uint(phys_page) >= p.num_pages) continue;
            if constexpr (KvMode == 2) {
                ulong rec_base = grain_4o6kv_record_base(uint(phys_page), pt, 0u, p.num_kv_heads, hkv, D);
                for (uint off = 0u; off < off_end; ++off, rec_base += tok_stride_4o6) {
                    float pd = 0.0f;
                    if (active_lane) {
                        const device uchar* kr = K_cache_raw + rec_base;
                        const uint ku = uint(kr[data_off_4o6]) | (uint(kr[data_off_4o6 + 1u]) << 8u) |
                                        (uint(kr[data_off_4o6 + 2u]) << 16u) | (uint(kr[data_off_4o6 + 3u]) << 24u);
                        pd = (dot(q0, grain_fp4_4_scaled_f32(ku)) + dot(q1, grain_fp4_4_scaled_f32(ku >> 16u)))
                           * grain_fp8_e4m3_nonneg_to_float_x16384(kr[scale_off_4o6]);
                    }
                    const float sc = simd_sum(pd) * scale_log2;
                    const float m_new = max(m_max, sc);
                    const float a = (m_max == -INFINITY) ? 0.0f : exp2(m_max - m_new);
                    const float pv = exp2(sc - m_new);
                    l_sum = fma(l_sum, a, pv);
                    if (active_lane) {
                        const device uchar* vr = V_cache_raw + rec_base;
                        const uint vu = uint(vr[data_off_4o6]) | (uint(vr[data_off_4o6 + 1u]) << 8u) |
                                        (uint(vr[data_off_4o6 + 2u]) << 16u) | (uint(vr[data_off_4o6 + 3u]) << 24u);
                        const float pvs = pv * grain_fp8_e4m3_nonneg_to_float_x16384(vr[scale_off_4o6]);
                        o0 = fma(o0, float4(a), float4(pvs) * grain_fp4_4_scaled_f32(vu));
                        o1 = fma(o1, float4(a), float4(pvs) * grain_fp4_4_scaled_f32(vu >> 16u));
                    }
                    m_max = m_new;
                }
            } else {
                ulong kv_base = (ulong(uint(phys_page)) * ulong(pt) * ulong(p.num_kv_heads) + ulong(hkv)) * ulong(D);
                for (uint off = 0u; off < off_end; ++off, kv_base += tok_stride_elems) {
                    float4 k0 = float4(0.0f), k1 = float4(0.0f), v0 = float4(0.0f), v1 = float4(0.0f);
                    GRAIN_UNROLL_FULL
                    for (uint j = 0u; j < 4u; ++j) {
                        if (d0 + j < D) {
                            k0[j] = (KvMode == 1) ? grain_fp8_e4m3_finite_to_float(K_cache_raw[kv_base + d0 + j]) : float(K_bf16[kv_base + d0 + j]);
                            v0[j] = (KvMode == 1) ? grain_fp8_e4m3_finite_to_float(V_cache_raw[kv_base + d0 + j]) : float(V_bf16[kv_base + d0 + j]);
                        }
                        if (d1 + j < D) {
                            k1[j] = (KvMode == 1) ? grain_fp8_e4m3_finite_to_float(K_cache_raw[kv_base + d1 + j]) : float(K_bf16[kv_base + d1 + j]);
                            v1[j] = (KvMode == 1) ? grain_fp8_e4m3_finite_to_float(V_cache_raw[kv_base + d1 + j]) : float(V_bf16[kv_base + d1 + j]);
                        }
                    }
                    const float sc = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale_log2;
                    const float m_new = max(m_max, sc);
                    const float a = (m_max == -INFINITY) ? 0.0f : exp2(m_max - m_new);
                    const float pv = exp2(sc - m_new);
                    l_sum = fma(l_sum, a, pv);
                    o0 = fma(o0, float4(a), float4(pv) * v0);
                    o1 = fma(o1, float4(a), float4(pv) * v1);
                    m_max = m_new;
                }
            }
        }
        const uint dst = simd_id * 256u + d0;
        GRAIN_UNROLL_FULL
        for (uint j = 0u; j < 4u; ++j) {
            if (d0 + j < D) tg_o[dst + j] = o0[j];
            if (d1 + j < D) tg_o[dst + 4u + j] = o1[j];
        }
        if (lane == 0u) { tg_m[simd_id] = m_max; tg_l[simd_id] = l_sum; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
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
                        GRAIN_UNROLL_FULL
                        for (uint j = 0u; j < 4u; ++j) {
                            if (d0 + j < D) os0[j] = tg_o[src + j];
                            if (d1 + j < D) os1[j] = tg_o[src + 4u + j];
                        }
                        o_all0 = fma(float4(w), os0, o_all0);
                        o_all1 = fma(float4(w), os1, o_all1);
                    }
                }
            }
            const float inv_l = (l_all > 0.0f) ? (v_sc_global / l_all) : 0.0f;
            o_all0 *= inv_l; o_all1 *= inv_l;
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (d0 + j < D) {
                    if (p.has_output_gate != 0u) o_all0[j] *= qsa_sigmoid(float(gate_in[o_base + d0 + j]));
                    O[o_base + d0 + j] = bfloat(o_all0[j]);
                }
                if (d1 + j < D) {
                    if (p.has_output_gate != 0u) o_all1[j] *= qsa_sigmoid(float(gate_in[o_base + d1 + j]));
                    O[o_base + d1 + j] = bfloat(o_all1[j]);
                }
            }
        }
    }
}

// QSA Paged Decode (M=1/seq, B>=1, D=256 / D=128).
// Dispatch:
//   threadgroupsPerGrid   = (num_q_heads, B, 1)
//   threadsPerThreadgroup = (128, 1, 1)
template <int KvMode>
[[kernel]] void qsa_decode_impl(
    device const bfloat* Q                [[buffer(0)]],
    device const uchar* K_cache           [[buffer(1)]],
    device const uchar* V_cache           [[buffer(2)]],
    device const int* block_tables        [[buffer(3)]],
    device const int* selected_pages      [[buffer(4)]],
    device const int* seq_lens            [[buffer(5)]],
    device const bfloat* gate_in          [[buffer(6)]],
    device bfloat* O                      [[buffer(7)]],
    constant GrainQsaAttnParams& p        [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint simd_id                          [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]])
{
    const uint hq = tgid.x;
    const uint b = tgid.y;
    if (hq >= p.num_q_heads || b >= p.B) {
        return;
    }

    const int slen_i = seq_lens[b];
    const uint kv_limit = (slen_i > 0) ? uint(slen_i) : 0u;

    threadgroup float tg_o[4 * 256];
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];

    qsa_dispatch_core<KvMode>(
        b, b, hq, kv_limit,
        Q, K_cache, V_cache, block_tables, selected_pages, gate_in, O, p,
        tg_o, tg_m, tg_l, tid, simd_id, lane);
}

// QSA Ragged Paged Extend (M>=1, B>=1, D=256 / D=128).
// Dispatch:
//   threadgroupsPerGrid   = (num_q_heads, M, 1)
//   threadsPerThreadgroup = (128, 1, 1)
template <int KvMode>
[[kernel]] void qsa_extend_impl(
    device const bfloat* Q                [[buffer(0)]],
    device const uchar* K_cache           [[buffer(1)]],
    device const uchar* V_cache           [[buffer(2)]],
    device const int* block_tables        [[buffer(3)]],
    device const int* selected_pages      [[buffer(4)]],
    device const int* seq_lens            [[buffer(5)]],
    device const int* req_idx             [[buffer(6)]],
    device const int* q_pos               [[buffer(7)]],
    device const bfloat* gate_in          [[buffer(8)]],
    device bfloat* O                      [[buffer(9)]],
    constant GrainQsaAttnParams& p        [[buffer(10)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint simd_id                          [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]])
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
    const uint kv_limit = (valid && slen_i > 0) ? min(uint(pos_i) + 1u, uint(slen_i)) : 0u;
    const uint b = valid ? uint(req_i) : 0u;

    threadgroup float tg_o[4 * 256];
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];

    qsa_dispatch_core<KvMode>(
        row, b, hq, kv_limit,
        Q, K_cache, V_cache, block_tables, selected_pages, gate_in, O, p,
        tg_o, tg_m, tg_l, tid, simd_id, lane);
}

template [[host_name("qsa_decode_bf16_d256")]] kernel void qsa_decode_impl<0>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device const int*, device const int*,
    device const bfloat*, device bfloat*, constant GrainQsaAttnParams&,
    uint2, uint, uint, uint);

template [[host_name("qsa_decode_fp8_d256")]] kernel void qsa_decode_impl<1>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device const int*, device const int*,
    device const bfloat*, device bfloat*, constant GrainQsaAttnParams&,
    uint2, uint, uint, uint);

template [[host_name("qsa_decode_4o6_d256")]] kernel void qsa_decode_impl<2>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device const int*, device const int*,
    device const bfloat*, device bfloat*, constant GrainQsaAttnParams&,
    uint2, uint, uint, uint);

template [[host_name("qsa_extend_bf16_d256")]] kernel void qsa_extend_impl<0>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device const int*, device const int*,
    device const int*, device const int*, device const bfloat*,
    device bfloat*, constant GrainQsaAttnParams&,
    uint2, uint, uint, uint);

template [[host_name("qsa_extend_4o6_d256")]] kernel void qsa_extend_impl<2>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device const int*, device const int*,
    device const int*, device const int*, device const bfloat*,
    device bfloat*, constant GrainQsaAttnParams&,
    uint2, uint, uint, uint);
