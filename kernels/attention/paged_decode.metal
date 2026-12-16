#include <metal_stdlib>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/attention.h"

using namespace metal;

// Helper: unpack 4 FP8 E4M3 bytes into float4 using hardware metal::unpack<float>.
GRAIN_INLINE float4 grain_unpack_fp8_4(uchar4 raw) {
    packed_vec<uchar, 8> buf;
    buf[0] = raw.x;
    buf[1] = raw.y;
    buf[2] = raw.z;
    buf[3] = raw.w;
    buf[4] = 0u;
    buf[5] = 0u;
    buf[6] = 0u;
    buf[7] = 0u;
    vec<float, 8> v = grain_unpack_fp8_e4m3_8<float>(buf);
    return float4(v[0], v[1], v[2], v[3]);
}

// Helper: unpack 8 FP8 E4M3 bytes into two float4s using one hardware metal::unpack<float>.
GRAIN_INLINE void grain_unpack_fp8_8_pair(uchar4 lo, uchar4 hi, thread float4& out0, thread float4& out1) {
    packed_vec<uchar, 8> buf;
    buf[0] = lo.x;
    buf[1] = lo.y;
    buf[2] = lo.z;
    buf[3] = lo.w;
    buf[4] = hi.x;
    buf[5] = hi.y;
    buf[6] = hi.z;
    buf[7] = hi.w;
    vec<float, 8> v = grain_unpack_fp8_e4m3_8<float>(buf);
    out0 = float4(v[0], v[1], v[2], v[3]);
    out1 = float4(v[4], v[5], v[6], v[7]);
}

// Split-KV Paged GQA Decode (M=1 per request, B >= 1 batched requests, D <= 256).
// Uses base-2 (GRAIN_LOG2E) online FP32 softmax across physical paged KV planes.
//
// - Each simdgroup (32 lanes) owns 1 Q head (4 elems/lane for D <= 128, 8 elems/lane for D <= 256).
// - 4 simdgroups/TG share 1 KV head when GQA >= 4.
// - Inactive requests (seq_lens[b] <= 0) or empty splits cleanly write partial_lse = -INF
//   and partial_O = 0.0f so poisoned scratch never leaks into combine.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(num_q_heads, 4), num_splits, B)
//   threadsPerThreadgroup = (128, 1, 1)
template <bool IsFP8>
[[kernel]] void paged_decode_impl(
    device const bfloat* Q                 [[buffer(0)]],
    device const uchar* K_cache_raw        [[buffer(1)]],
    device const uchar* V_cache_raw        [[buffer(2)]],
    device const int* block_tables         [[buffer(3)]],
    device const int* seq_lens             [[buffer(4)]],
    device float* partial_O                [[buffer(5)]], // [B, num_splits, H_q, D]
    device float* partial_lse              [[buffer(6)]], // [B, num_splits, H_q] (base-2)
    constant GrainPagedDecodeParams& p     [[buffer(7)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const uint hq = tgid.x * 4u + simd_id;
    const uint split_idx = tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || split_idx >= p.num_splits || hq >= p.num_q_heads) {
        return;
    }

    const uint D = p.head_dim;
    const ulong lse_idx = (ulong(b) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.num_q_heads) + ulong(hq);
    const ulong po_base = lse_idx * ulong(D);

    const int slen_i = seq_lens[b];
    if (slen_i <= 0 || p.page_tokens == 0u) {
        if (lane == 0u) {
            partial_lse[lse_idx] = -INFINITY;
        }
        for (uint d = lane; d < D; d += 32u) {
            partial_O[po_base + d] = 0.0f;
        }
        return;
    }

    const uint seq_len = uint(slen_i);
    const uint chunk = grain_div_ceil_u32(seq_len, p.num_splits);
    const uint t_start = split_idx * chunk;
    const uint t_end = min(seq_len, t_start + chunk);
    if (t_start >= t_end) {
        if (lane == 0u) {
            partial_lse[lse_idx] = -INFINITY;
        }
        for (uint d = lane; d < D; d += 32u) {
            partial_O[po_base + d] = 0.0f;
        }
        return;
    }

    const uint gqa = p.num_q_heads / p.num_kv_heads;
    const uint hkv = hq / gqa;
    const ulong q_base = grain_offset_2d(b, p.q_stride, hq * D);

    const float scale_log2 = p.sm_scale * GRAIN_LOG2E * (IsFP8 ? p.k_scale : 1.0f);
    const float v_scale = IsFP8 ? p.v_scale : 1.0f;

    const device bfloat* K_bf16 = reinterpret_cast<device const bfloat*>(K_cache_raw);
    const device bfloat* V_bf16 = reinterpret_cast<device const bfloat*>(V_cache_raw);

    const ulong bt_base = grain_offset_2d(b, p.max_pages_per_seq, 0u);
    const uint pt = p.page_tokens;
    const uint page_start = t_start / pt;
    const uint page_end = (t_end - 1u) / pt;
    const ulong tok_stride_elems = ulong(p.num_kv_heads) * ulong(D);

    if (D <= 128u) {
        const uint d0 = lane * 4u;
        float4 q_reg = float4(0.0f);
        if (d0 + 3u < D) {
            q_reg = float4(
                float(Q[q_base + d0]),
                float(Q[q_base + d0 + 1u]),
                float(Q[q_base + d0 + 2u]),
                float(Q[q_base + d0 + 3u]));
        } else {
            for (uint j = 0; j < 4u; ++j) {
                if (d0 + j < D) {
                    q_reg[j] = float(Q[q_base + d0 + j]);
                }
            }
        }

        float m_max = -INFINITY;
        float l_sum = 0.0f;
        float4 o_acc = float4(0.0f);

        for (uint page_idx = page_start; page_idx <= page_end; ++page_idx) {
            const int phys_page = block_tables[bt_base + page_idx];
            if (phys_page < 0 || uint(phys_page) >= p.num_pages) {
                continue;
            }
            const uint page_tok_base = page_idx * pt;
            const uint off_start = (page_idx == page_start) ? (t_start - page_tok_base) : 0u;
            const uint off_end = (page_idx == page_end) ? (t_end - page_tok_base) : pt;

            ulong kv_base = (((ulong(uint(phys_page)) * ulong(pt) + ulong(off_start))
                              * ulong(p.num_kv_heads)) + ulong(hkv)) * ulong(D);

            for (uint off = off_start; off < off_end; ++off, kv_base += tok_stride_elems) {
                float4 k_reg = float4(0.0f);
                float4 v_reg = float4(0.0f);
                if constexpr (IsFP8) {
                    if (d0 + 3u < D) {
                        const uchar4 kr = uchar4(K_cache_raw[kv_base + d0],
                                                 K_cache_raw[kv_base + d0 + 1u],
                                                 K_cache_raw[kv_base + d0 + 2u],
                                                 K_cache_raw[kv_base + d0 + 3u]);
                        const uchar4 vr = uchar4(V_cache_raw[kv_base + d0],
                                                 V_cache_raw[kv_base + d0 + 1u],
                                                 V_cache_raw[kv_base + d0 + 2u],
                                                 V_cache_raw[kv_base + d0 + 3u]);
                        k_reg = grain_unpack_fp8_4(kr);
                        v_reg = grain_unpack_fp8_4(vr);
                    } else {
                        uchar4 kr(0u), vr(0u);
                        for (uint j = 0; j < 4u; ++j) {
                            if (d0 + j < D) {
                                kr[j] = K_cache_raw[kv_base + d0 + j];
                                vr[j] = V_cache_raw[kv_base + d0 + j];
                            }
                        }
                        k_reg = grain_unpack_fp8_4(kr);
                        v_reg = grain_unpack_fp8_4(vr);
                    }
                } else {
                    if (d0 + 3u < D) {
                        k_reg = float4(
                            float(K_bf16[kv_base + d0]),
                            float(K_bf16[kv_base + d0 + 1u]),
                            float(K_bf16[kv_base + d0 + 2u]),
                            float(K_bf16[kv_base + d0 + 3u]));
                        v_reg = float4(
                            float(V_bf16[kv_base + d0]),
                            float(V_bf16[kv_base + d0 + 1u]),
                            float(V_bf16[kv_base + d0 + 2u]),
                            float(V_bf16[kv_base + d0 + 3u]));
                    } else {
                        for (uint j = 0; j < 4u; ++j) {
                            if (d0 + j < D) {
                                k_reg[j] = float(K_bf16[kv_base + d0 + j]);
                                v_reg[j] = float(V_bf16[kv_base + d0 + j]);
                            }
                        }
                    }
                }

                const float partial_dot = dot(q_reg, k_reg);
                const float score_log2 = simd_sum(partial_dot) * scale_log2;

                const float m_new = max(m_max, score_log2);
                const float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - m_new);
                const float p_val = exp2(score_log2 - m_new);
                l_sum = fma(l_sum, alpha, p_val);
                o_acc = fma(o_acc, float4(alpha), float4(p_val) * v_reg);
                m_max = m_new;
            }
        }

        if (l_sum > 0.0f) {
            const float inv_l = v_scale / l_sum;
            o_acc *= inv_l;
            if (lane == 0u) {
                partial_lse[lse_idx] = m_max + log2(l_sum);
            }
        } else {
            o_acc = float4(0.0f);
            if (lane == 0u) {
                partial_lse[lse_idx] = -INFINITY;
            }
        }

        for (uint j = 0; j < 4u; ++j) {
            if (d0 + j < D) {
                partial_O[po_base + d0 + j] = o_acc[j];
            }
        }
    } else {
        // 128 < D <= 256: 2 float4 registers per lane (d0 = lane*8, d1 = lane*8 + 4)
        const uint d0 = lane * 8u;
        const uint d1 = d0 + 4u;
        float4 q0 = float4(0.0f);
        float4 q1 = float4(0.0f);
        if (d1 + 3u < D) {
            q0 = float4(float(Q[q_base + d0]), float(Q[q_base + d0 + 1u]),
                        float(Q[q_base + d0 + 2u]), float(Q[q_base + d0 + 3u]));
            q1 = float4(float(Q[q_base + d1]), float(Q[q_base + d1 + 1u]),
                        float(Q[q_base + d1 + 2u]), float(Q[q_base + d1 + 3u]));
        } else {
            for (uint j = 0; j < 4u; ++j) {
                if (d0 + j < D) q0[j] = float(Q[q_base + d0 + j]);
                if (d1 + j < D) q1[j] = float(Q[q_base + d1 + j]);
            }
        }

        float m_max = -INFINITY;
        float l_sum = 0.0f;
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);

        for (uint page_idx = page_start; page_idx <= page_end; ++page_idx) {
            const int phys_page = block_tables[bt_base + page_idx];
            if (phys_page < 0 || uint(phys_page) >= p.num_pages) {
                continue;
            }
            const uint page_tok_base = page_idx * pt;
            const uint off_start = (page_idx == page_start) ? (t_start - page_tok_base) : 0u;
            const uint off_end = (page_idx == page_end) ? (t_end - page_tok_base) : pt;

            ulong kv_base = (((ulong(uint(phys_page)) * ulong(pt) + ulong(off_start))
                              * ulong(p.num_kv_heads)) + ulong(hkv)) * ulong(D);

            for (uint off = off_start; off < off_end; ++off, kv_base += tok_stride_elems) {
                float4 k0 = float4(0.0f), k1 = float4(0.0f);
                float4 v0 = float4(0.0f), v1 = float4(0.0f);
                if constexpr (IsFP8) {
                    uchar4 kr0(0u), kr1(0u), vr0(0u), vr1(0u);
                    if (d1 + 3u < D) {
                        kr0 = uchar4(K_cache_raw[kv_base + d0], K_cache_raw[kv_base + d0 + 1u],
                                     K_cache_raw[kv_base + d0 + 2u], K_cache_raw[kv_base + d0 + 3u]);
                        kr1 = uchar4(K_cache_raw[kv_base + d1], K_cache_raw[kv_base + d1 + 1u],
                                     K_cache_raw[kv_base + d1 + 2u], K_cache_raw[kv_base + d1 + 3u]);
                        vr0 = uchar4(V_cache_raw[kv_base + d0], V_cache_raw[kv_base + d0 + 1u],
                                     V_cache_raw[kv_base + d0 + 2u], V_cache_raw[kv_base + d0 + 3u]);
                        vr1 = uchar4(V_cache_raw[kv_base + d1], V_cache_raw[kv_base + d1 + 1u],
                                     V_cache_raw[kv_base + d1 + 2u], V_cache_raw[kv_base + d1 + 3u]);
                    } else {
                        for (uint j = 0; j < 4u; ++j) {
                            if (d0 + j < D) { kr0[j] = K_cache_raw[kv_base + d0 + j]; vr0[j] = V_cache_raw[kv_base + d0 + j]; }
                            if (d1 + j < D) { kr1[j] = K_cache_raw[kv_base + d1 + j]; vr1[j] = V_cache_raw[kv_base + d1 + j]; }
                        }
                    }
                    grain_unpack_fp8_8_pair(kr0, kr1, k0, k1);
                    grain_unpack_fp8_8_pair(vr0, vr1, v0, v1);
                } else {
                    if (d1 + 3u < D) {
                        k0 = float4(float(K_bf16[kv_base + d0]), float(K_bf16[kv_base + d0 + 1u]),
                                    float(K_bf16[kv_base + d0 + 2u]), float(K_bf16[kv_base + d0 + 3u]));
                        k1 = float4(float(K_bf16[kv_base + d1]), float(K_bf16[kv_base + d1 + 1u]),
                                    float(K_bf16[kv_base + d1 + 2u]), float(K_bf16[kv_base + d1 + 3u]));
                        v0 = float4(float(V_bf16[kv_base + d0]), float(V_bf16[kv_base + d0 + 1u]),
                                    float(V_bf16[kv_base + d0 + 2u]), float(V_bf16[kv_base + d0 + 3u]));
                        v1 = float4(float(V_bf16[kv_base + d1]), float(V_bf16[kv_base + d1 + 1u]),
                                    float(V_bf16[kv_base + d1 + 2u]), float(V_bf16[kv_base + d1 + 3u]));
                    } else {
                        for (uint j = 0; j < 4u; ++j) {
                            if (d0 + j < D) { k0[j] = float(K_bf16[kv_base + d0 + j]); v0[j] = float(V_bf16[kv_base + d0 + j]); }
                            if (d1 + j < D) { k1[j] = float(K_bf16[kv_base + d1 + j]); v1[j] = float(V_bf16[kv_base + d1 + j]); }
                        }
                    }
                }

                const float partial_dot = dot(q0, k0) + dot(q1, k1);
                const float score_log2 = simd_sum(partial_dot) * scale_log2;

                const float m_new = max(m_max, score_log2);
                const float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - m_new);
                const float p_val = exp2(score_log2 - m_new);
                l_sum = fma(l_sum, alpha, p_val);
                o0 = fma(o0, float4(alpha), float4(p_val) * v0);
                o1 = fma(o1, float4(alpha), float4(p_val) * v1);
                m_max = m_new;
            }
        }

        if (l_sum > 0.0f) {
            const float inv_l = v_scale / l_sum;
            o0 *= inv_l;
            o1 *= inv_l;
            if (lane == 0u) {
                partial_lse[lse_idx] = m_max + log2(l_sum);
            }
        } else {
            o0 = float4(0.0f);
            o1 = float4(0.0f);
            if (lane == 0u) {
                partial_lse[lse_idx] = -INFINITY;
            }
        }

        for (uint j = 0; j < 4u; ++j) {
            if (d0 + j < D) partial_O[po_base + d0 + j] = o0[j];
            if (d1 + j < D) partial_O[po_base + d1 + j] = o1[j];
        }
    }
}

template [[host_name("paged_decode_bf16")]] kernel void paged_decode_impl<false>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device const int*, device float*, device float*,
    constant GrainPagedDecodeParams&, uint3, uint, uint);

template [[host_name("paged_decode_fp8")]] kernel void paged_decode_impl<true>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device const int*, device float*, device float*,
    constant GrainPagedDecodeParams&, uint3, uint, uint);

// Split-KV Paged GQA Decode directly over block-16 4o6kv KV planes (zero KV gather, zero LUT!).
// Compatible with `paged_decode_combine`; supports D=128 (72 B/head), D=256 (144 B/head),
// and any D % 16 == 0 (D <= 256).
//
// When GQA >= 4 (4 Q heads in the TG share 1 KV head, e.g. Qwen3 32Q/8KV D=128 and
// Qwen4 QSA 16Q/2KV D=256), the 4 simdgroups split the token range 4-ways with each
// simdgroup holding all 4 Q heads in registers — cutting K/V DRAM reads and FP4/FP8
// dequantization ALU work by 4x with a single end-of-loop TG merge (4 KiB TG SRAM).
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(num_q_heads, 4), num_splits, B)
//   threadsPerThreadgroup = (128, 1, 1)
[[kernel]] void paged_decode_4o6(
    device const bfloat* Q                 [[buffer(0)]],
    device const uchar* K_cache_raw        [[buffer(1)]],
    device const uchar* V_cache_raw        [[buffer(2)]],
    device const int* block_tables         [[buffer(3)]],
    device const int* seq_lens             [[buffer(4)]],
    device float* partial_O                [[buffer(5)]], // [B, num_splits, H_q, D]
    device float* partial_lse              [[buffer(6)]], // [B, num_splits, H_q] (base-2)
    constant GrainPagedDecodeParams& p     [[buffer(7)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const uint hq0 = tgid.x * 4u;
    const uint hq = hq0 + simd_id;
    const uint split_idx = tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || split_idx >= p.num_splits || hq0 >= p.num_q_heads) {
        return;
    }

    const uint D = p.head_dim;
    const int slen_i = seq_lens[b];
    if (slen_i <= 0 || p.page_tokens == 0u || D == 0u || (D & 15u) != 0u) {
        if (hq < p.num_q_heads) {
            const ulong lse_idx = (ulong(b) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.num_q_heads) + ulong(hq);
            const ulong po_base = lse_idx * ulong(D);
            if (lane == 0u) partial_lse[lse_idx] = -INFINITY;
            for (uint d = lane; d < D; d += 32u) partial_O[po_base + d] = 0.0f;
        }
        return;
    }

    const uint seq_len = uint(slen_i);
    const uint chunk = grain_div_ceil_u32(seq_len, p.num_splits);
    const uint t_start = split_idx * chunk;
    const uint t_end = min(seq_len, t_start + chunk);
    if (t_start >= t_end) {
        if (hq < p.num_q_heads) {
            const ulong lse_idx = (ulong(b) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.num_q_heads) + ulong(hq);
            const ulong po_base = lse_idx * ulong(D);
            if (lane == 0u) partial_lse[lse_idx] = -INFINITY;
            for (uint d = lane; d < D; d += 32u) partial_O[po_base + d] = 0.0f;
        }
        return;
    }

    const uint gqa = p.num_q_heads / p.num_kv_heads;
    const bool shared_hkv = (gqa >= 4u) && (hq0 + 3u < p.num_q_heads) &&
                            ((hq0 / gqa) == ((hq0 + 3u) / gqa));

    const float k_sc_global = (p.k_scale > 0.0f) ? p.k_scale : 1.0f;
    const float v_sc_global = (p.v_scale > 0.0f) ? p.v_scale : 1.0f;
    const float scale_log2 = p.sm_scale * GRAIN_LOG2E * k_sc_global;

    const uint data_bytes = D >> 1u;
    const uint head_bytes = grain_4o6kv_head_bytes(D);
    const ulong tok_stride_bytes = ulong(p.num_kv_heads) * ulong(head_bytes);
    const ulong bt_base = grain_offset_2d(b, p.max_pages_per_seq, 0u);
    const uint pt = p.page_tokens;

    // 4 KiB TG scratch for end-of-split reduction across 4 simdgroups (keeps 8 TGs/core residency!)
    threadgroup float tg_o[4 * 256];
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];

    if (shared_hkv && D == 128u) {
        // Fast path: 4 Q heads per simdgroup, 4 simdgroups split [t_start, t_end) 4-ways!
        const uint hkv = hq0 / gqa;
        const uint split_len = t_end - t_start;
        const uint sg_chunk = grain_div_ceil_u32(split_len, 4u);
        const uint sg_start = t_start + simd_id * sg_chunk;
        const uint sg_end = min(t_end, sg_start + sg_chunk);

        const uint d0 = lane * 4u;
        const uint data_off = lane * 2u;
        const uint scale_off = 64u + (lane >> 2u);
        const ulong qb = grain_offset_2d(b, p.q_stride, hq0 * 128u) + d0;
        const bfloat4 q0_bf = *reinterpret_cast<device const bfloat4*>(Q + qb);
        const bfloat4 q1_bf = *reinterpret_cast<device const bfloat4*>(Q + qb + 128u);
        const bfloat4 q2_bf = *reinterpret_cast<device const bfloat4*>(Q + qb + 256u);
        const bfloat4 q3_bf = *reinterpret_cast<device const bfloat4*>(Q + qb + 384u);

        float4 m_max = float4(-INFINITY);
        float4 l_sum = float4(0.0f);
        float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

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

                ulong rec_base = grain_4o6kv_record_base(
                    uint(phys_page), pt, off_start, p.num_kv_heads, hkv, 128u);

                for (uint off = off_start; off < off_end; ++off, rec_base += tok_stride_bytes) {
                    const device uchar* k_rec = K_cache_raw + rec_base;
                    const uint k_u16 = uint(*reinterpret_cast<device const ushort*>(k_rec + data_off));
                    const float k_sc = grain_fp8_e4m3_nonneg_to_float_x16384(k_rec[scale_off]);
                    const float4 k_s = grain_fp4_4_scaled_f32(k_u16);
                    const float4 pd = float4(
                        dot(float4(q0_bf), k_s), dot(float4(q1_bf), k_s),
                        dot(float4(q2_bf), k_s), dot(float4(q3_bf), k_s)) * k_sc;
                    const float4 scores = simd_sum(pd) * scale_log2;

                    const device uchar* v_rec = V_cache_raw + rec_base;
                    const uint v_u16 = uint(*reinterpret_cast<device const ushort*>(v_rec + data_off));
                    const float4 v_s = grain_fp4_4_scaled_f32(v_u16);
                    const float v_sc = grain_fp8_e4m3_nonneg_to_float_x16384(v_rec[scale_off]);

                    // Uniform across all 32 lanes (scores & m_max are simd-uniform):
                    // >98% of tokens have scores <= m_max, skipping 4 exp2 + 16 rescale FMAs!
                    if (any(scores > m_max)) {
                        const float4 m_new = max(m_max, scores);
                        const float4 alpha = select(exp2(m_max - m_new), float4(0.0f), m_max == float4(-INFINITY));
                        const float4 p_val = exp2(scores - m_new);
                        l_sum = fma(l_sum, alpha, p_val);
                        const float4 p_vs = p_val * v_sc;
                        o0 = fma(o0, float4(alpha.x), float4(p_vs.x) * v_s);
                        o1 = fma(o1, float4(alpha.y), float4(p_vs.y) * v_s);
                        o2 = fma(o2, float4(alpha.z), float4(p_vs.z) * v_s);
                        o3 = fma(o3, float4(alpha.w), float4(p_vs.w) * v_s);
                        m_max = m_new;
                    } else {
                        const float4 p_val = exp2(scores - m_max);
                        l_sum += p_val;
                        const float4 p_vs = p_val * v_sc;
                        o0 = fma(float4(p_vs.x), v_s, o0);
                        o1 = fma(float4(p_vs.y), v_s, o1);
                        o2 = fma(float4(p_vs.z), v_s, o2);
                        o3 = fma(float4(p_vs.w), v_s, o3);
                    }
                }
            }
        }

        // Merge 4 simdgroup partials sequentially per Q head h in 0..3 using 2 KiB of tg_o
        const ulong lse_base = (ulong(b) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.num_q_heads) + ulong(hq0);
        for (uint h = 0u; h < 4u; ++h) {
            const float4 oh = (h == 0u) ? o0 : ((h == 1u) ? o1 : ((h == 2u) ? o2 : o3));
            const uint dst = simd_id * 128u + d0;
            tg_o[dst]      = oh.x;
            tg_o[dst + 1u] = oh.y;
            tg_o[dst + 2u] = oh.z;
            tg_o[dst + 3u] = oh.w;
            if (lane == 0u) {
                tg_m[simd_id] = m_max[h];
                tg_l[simd_id] = l_sum[h];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id == 0u) {
                const float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
                const ulong lse_idx = lse_base + ulong(h);
                const ulong po_base = lse_idx * 128ull;
                if (!isfinite(m_all)) {
                    if (lane == 0u) partial_lse[lse_idx] = -INFINITY;
                    partial_O[po_base + d0]      = 0.0f;
                    partial_O[po_base + d0 + 1u] = 0.0f;
                    partial_O[po_base + d0 + 2u] = 0.0f;
                    partial_O[po_base + d0 + 3u] = 0.0f;
                } else {
                    float l_all = 0.0f;
                    float4 o_all = float4(0.0f);
                    GRAIN_UNROLL_FULL
                    for (uint s = 0u; s < 4u; ++s) {
                        const float ms = tg_m[s];
                        if (isfinite(ms)) {
                            const float w = exp2(ms - m_all);
                            l_all = fma(w, tg_l[s], l_all);
                            const uint src = s * 128u + d0;
                            const float4 os = float4(tg_o[src], tg_o[src + 1u], tg_o[src + 2u], tg_o[src + 3u]);
                            o_all = fma(float4(w), os, o_all);
                        }
                    }
                    const float inv_l = (l_all > 0.0f) ? (v_sc_global / l_all) : 0.0f;
                    o_all *= inv_l;
                    if (lane == 0u) {
                        partial_lse[lse_idx] = (l_all > 0.0f) ? (m_all + log2(l_all)) : -INFINITY;
                    }
                    partial_O[po_base + d0]      = o_all.x;
                    partial_O[po_base + d0 + 1u] = o_all.y;
                    partial_O[po_base + d0 + 2u] = o_all.z;
                    partial_O[po_base + d0 + 3u] = o_all.w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    if (shared_hkv && D == 256u) {
        // Fast path: D=256 (Qwen4 QSA) — 4 Q heads per simdgroup, 4-way token split!
        const uint hkv = hq0 / gqa;
        const uint split_len = t_end - t_start;
        const uint sg_chunk = grain_div_ceil_u32(split_len, 4u);
        const uint sg_start = t_start + simd_id * sg_chunk;
        const uint sg_end = min(t_end, sg_start + sg_chunk);

        const uint d0 = lane * 8u;
        const uint d1 = d0 + 4u;
        const uint data_off = lane * 4u;
        const uint scale_off = 128u + (lane >> 1u);
        const ulong qb = grain_offset_2d(b, p.q_stride, hq0 * 256u) + d0;

        const bfloat4 q0a = *reinterpret_cast<device const bfloat4*>(Q + qb);
        const bfloat4 q0b = *reinterpret_cast<device const bfloat4*>(Q + qb + 4u);
        const bfloat4 q1a = *reinterpret_cast<device const bfloat4*>(Q + qb + 256u);
        const bfloat4 q1b = *reinterpret_cast<device const bfloat4*>(Q + qb + 260u);
        const bfloat4 q2a = *reinterpret_cast<device const bfloat4*>(Q + qb + 512u);
        const bfloat4 q2b = *reinterpret_cast<device const bfloat4*>(Q + qb + 516u);
        const bfloat4 q3a = *reinterpret_cast<device const bfloat4*>(Q + qb + 768u);
        const bfloat4 q3b = *reinterpret_cast<device const bfloat4*>(Q + qb + 772u);

        float4 m_max = float4(-INFINITY);
        float4 l_sum = float4(0.0f);
        float4 o0a = float4(0.0f), o0b = float4(0.0f);
        float4 o1a = float4(0.0f), o1b = float4(0.0f);
        float4 o2a = float4(0.0f), o2b = float4(0.0f);
        float4 o3a = float4(0.0f), o3b = float4(0.0f);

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

                ulong rec_base = grain_4o6kv_record_base(
                    uint(phys_page), pt, off_start, p.num_kv_heads, hkv, 256u);

                for (uint off = off_start; off < off_end; ++off, rec_base += tok_stride_bytes) {
                    const device uchar* k_rec = K_cache_raw + rec_base;
                    const uint k_u32 = *reinterpret_cast<device const uint*>(k_rec + data_off);
                    const float k_sc = grain_fp8_e4m3_nonneg_to_float_x16384(k_rec[scale_off]);
                    const float4 ka = grain_fp4_4_scaled_f32(k_u32);
                    const float4 kb = grain_fp4_4_scaled_f32(k_u32 >> 16u);
                    const float4 pd = float4(
                        dot(float4(q0a), ka) + dot(float4(q0b), kb),
                        dot(float4(q1a), ka) + dot(float4(q1b), kb),
                        dot(float4(q2a), ka) + dot(float4(q2b), kb),
                        dot(float4(q3a), ka) + dot(float4(q3b), kb)) * k_sc;
                    const float4 scores = simd_sum(pd) * scale_log2;

                    const device uchar* v_rec = V_cache_raw + rec_base;
                    const uint v_u32 = *reinterpret_cast<device const uint*>(v_rec + data_off);
                    const float4 va = grain_fp4_4_scaled_f32(v_u32);
                    const float4 vb = grain_fp4_4_scaled_f32(v_u32 >> 16u);
                    const float v_sc = grain_fp8_e4m3_nonneg_to_float_x16384(v_rec[scale_off]);

                    if (any(scores > m_max)) {
                        const float4 m_new = max(m_max, scores);
                        const float4 alpha = select(exp2(m_max - m_new), float4(0.0f), m_max == float4(-INFINITY));
                        const float4 p_val = exp2(scores - m_new);
                        l_sum = fma(l_sum, alpha, p_val);
                        const float4 p_vs = p_val * v_sc;
                        o0a = fma(o0a, float4(alpha.x), float4(p_vs.x) * va);
                        o0b = fma(o0b, float4(alpha.x), float4(p_vs.x) * vb);
                        o1a = fma(o1a, float4(alpha.y), float4(p_vs.y) * va);
                        o1b = fma(o1b, float4(alpha.y), float4(p_vs.y) * vb);
                        o2a = fma(o2a, float4(alpha.z), float4(p_vs.z) * va);
                        o2b = fma(o2b, float4(alpha.z), float4(p_vs.z) * vb);
                        o3a = fma(o3a, float4(alpha.w), float4(p_vs.w) * va);
                        o3b = fma(o3b, float4(alpha.w), float4(p_vs.w) * vb);
                        m_max = m_new;
                    } else {
                        const float4 p_val = exp2(scores - m_max);
                        l_sum += p_val;
                        const float4 p_vs = p_val * v_sc;
                        o0a = fma(float4(p_vs.x), va, o0a);
                        o0b = fma(float4(p_vs.x), vb, o0b);
                        o1a = fma(float4(p_vs.y), va, o1a);
                        o1b = fma(float4(p_vs.y), vb, o1b);
                        o2a = fma(float4(p_vs.z), va, o2a);
                        o2b = fma(float4(p_vs.z), vb, o2b);
                        o3a = fma(float4(p_vs.w), va, o3a);
                        o3b = fma(float4(p_vs.w), vb, o3b);
                    }
                }
            }
        }

        const ulong lse_base = (ulong(b) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.num_q_heads) + ulong(hq0);
        for (uint h = 0u; h < 4u; ++h) {
            const float4 oa = (h == 0u) ? o0a : ((h == 1u) ? o1a : ((h == 2u) ? o2a : o3a));
            const float4 ob = (h == 0u) ? o0b : ((h == 1u) ? o1b : ((h == 2u) ? o2b : o3b));
            const uint dst = simd_id * 256u + d0;
            tg_o[dst]      = oa.x; tg_o[dst + 1u] = oa.y; tg_o[dst + 2u] = oa.z; tg_o[dst + 3u] = oa.w;
            tg_o[dst + 4u] = ob.x; tg_o[dst + 5u] = ob.y; tg_o[dst + 6u] = ob.z; tg_o[dst + 7u] = ob.w;
            if (lane == 0u) {
                tg_m[simd_id] = m_max[h];
                tg_l[simd_id] = l_sum[h];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id == 0u) {
                const float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
                const ulong lse_idx = lse_base + ulong(h);
                const ulong po_base = lse_idx * 256ull;
                if (!isfinite(m_all)) {
                    if (lane == 0u) partial_lse[lse_idx] = -INFINITY;
                    partial_O[po_base + d0]      = 0.0f; partial_O[po_base + d0 + 1u] = 0.0f;
                    partial_O[po_base + d0 + 2u] = 0.0f; partial_O[po_base + d0 + 3u] = 0.0f;
                    partial_O[po_base + d1]      = 0.0f; partial_O[po_base + d1 + 1u] = 0.0f;
                    partial_O[po_base + d1 + 2u] = 0.0f; partial_O[po_base + d1 + 3u] = 0.0f;
                } else {
                    float l_all = 0.0f;
                    float4 o_all_a = float4(0.0f), o_all_b = float4(0.0f);
                    GRAIN_UNROLL_FULL
                    for (uint s = 0u; s < 4u; ++s) {
                        const float ms = tg_m[s];
                        if (isfinite(ms)) {
                            const float w = exp2(ms - m_all);
                            l_all = fma(w, tg_l[s], l_all);
                            const uint src = s * 256u + d0;
                            const float4 osa = float4(tg_o[src], tg_o[src + 1u], tg_o[src + 2u], tg_o[src + 3u]);
                            const float4 osb = float4(tg_o[src + 4u], tg_o[src + 5u], tg_o[src + 6u], tg_o[src + 7u]);
                            o_all_a = fma(float4(w), osa, o_all_a);
                            o_all_b = fma(float4(w), osb, o_all_b);
                        }
                    }
                    const float inv_l = (l_all > 0.0f) ? (v_sc_global / l_all) : 0.0f;
                    o_all_a *= inv_l;
                    o_all_b *= inv_l;
                    if (lane == 0u) {
                        partial_lse[lse_idx] = (l_all > 0.0f) ? (m_all + log2(l_all)) : -INFINITY;
                    }
                    partial_O[po_base + d0]      = o_all_a.x; partial_O[po_base + d0 + 1u] = o_all_a.y;
                    partial_O[po_base + d0 + 2u] = o_all_a.z; partial_O[po_base + d0 + 3u] = o_all_a.w;
                    partial_O[po_base + d1]      = o_all_b.x; partial_O[po_base + d1 + 1u] = o_all_b.y;
                    partial_O[po_base + d1 + 2u] = o_all_b.z; partial_O[po_base + d1 + 3u] = o_all_b.w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // General fallback: GQA < 4, partial head-group tail, or non-128/256 D % 16 == 0 (D <= 256)
    if (hq >= p.num_q_heads) {
        return;
    }
    const uint hkv = hq / gqa;
    const ulong lse_idx = (ulong(b) * ulong(p.num_splits) + ulong(split_idx)) * ulong(p.num_q_heads) + ulong(hq);
    const ulong po_base = lse_idx * ulong(D);
    const ulong q_base = grain_offset_2d(b, p.q_stride, hq * D);
    const uint page_start = t_start / pt;
    const uint page_end = (t_end - 1u) / pt;

    if (D <= 128u) {
        const uint d0 = lane * 4u;
        const bool active_lane = (d0 < D);
        const uint data_off = lane * 2u;
        const uint scale_off = data_bytes + (lane >> 2u);
        float4 q_reg = float4(0.0f);
        if (active_lane) {
            q_reg = float4(float(Q[q_base + d0]), float(Q[q_base + d0 + 1u]),
                           float(Q[q_base + d0 + 2u]), float(Q[q_base + d0 + 3u]));
        }

        float m_max = -INFINITY;
        float l_sum = 0.0f;
        float4 o_acc = float4(0.0f);

        for (uint page_idx = page_start; page_idx <= page_end; ++page_idx) {
            const int phys_page = block_tables[bt_base + page_idx];
            if (phys_page < 0 || uint(phys_page) >= p.num_pages) {
                continue;
            }
            const uint page_tok_base = page_idx * pt;
            const uint off_start = (page_idx == page_start) ? (t_start - page_tok_base) : 0u;
            const uint off_end = (page_idx == page_end) ? (t_end - page_tok_base) : pt;

            ulong rec_base = grain_4o6kv_record_base(
                uint(phys_page), pt, off_start, p.num_kv_heads, hkv, D);

            for (uint off = off_start; off < off_end; ++off, rec_base += tok_stride_bytes) {
                float partial_dot = 0.0f;
                if (active_lane) {
                    const device uchar* k_rec = K_cache_raw + rec_base;
                    const uint k_u16 = uint(k_rec[data_off]) | (uint(k_rec[data_off + 1u]) << 8u);
                    const float k_sc = grain_fp8_e4m3_nonneg_to_float_x16384(k_rec[scale_off]);
                    partial_dot = dot(q_reg, grain_fp4_4_scaled_f32(k_u16)) * k_sc;
                }
                const float score_log2 = simd_sum(partial_dot) * scale_log2;

                const float m_new = max(m_max, score_log2);
                const float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - m_new);
                const float p_val = exp2(score_log2 - m_new);
                l_sum = fma(l_sum, alpha, p_val);

                if (active_lane) {
                    const device uchar* v_rec = V_cache_raw + rec_base;
                    const uint v_u16 = uint(v_rec[data_off]) | (uint(v_rec[data_off + 1u]) << 8u);
                    const float p_vs = p_val * grain_fp8_e4m3_nonneg_to_float_x16384(v_rec[scale_off]);
                    o_acc = fma(o_acc, float4(alpha), float4(p_vs) * grain_fp4_4_scaled_f32(v_u16));
                }
                m_max = m_new;
            }
        }

        if (l_sum > 0.0f) {
            o_acc *= (v_sc_global / l_sum);
            if (lane == 0u) partial_lse[lse_idx] = m_max + log2(l_sum);
        } else {
            o_acc = float4(0.0f);
            if (lane == 0u) partial_lse[lse_idx] = -INFINITY;
        }
        if (active_lane) {
            partial_O[po_base + d0]      = o_acc.x;
            partial_O[po_base + d0 + 1u] = o_acc.y;
            partial_O[po_base + d0 + 2u] = o_acc.z;
            partial_O[po_base + d0 + 3u] = o_acc.w;
        }
    } else {
        const uint d0 = lane * 8u;
        const uint d1 = d0 + 4u;
        const bool active_lane = (d0 < D);
        const uint data_off = lane * 4u;
        const uint scale_off = data_bytes + (lane >> 1u);
        float4 q0 = float4(0.0f), q1 = float4(0.0f);
        if (active_lane) {
            q0 = float4(float(Q[q_base + d0]), float(Q[q_base + d0 + 1u]),
                        float(Q[q_base + d0 + 2u]), float(Q[q_base + d0 + 3u]));
            q1 = float4(float(Q[q_base + d1]), float(Q[q_base + d1 + 1u]),
                        float(Q[q_base + d1 + 2u]), float(Q[q_base + d1 + 3u]));
        }

        float m_max = -INFINITY;
        float l_sum = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);

        for (uint page_idx = page_start; page_idx <= page_end; ++page_idx) {
            const int phys_page = block_tables[bt_base + page_idx];
            if (phys_page < 0 || uint(phys_page) >= p.num_pages) {
                continue;
            }
            const uint page_tok_base = page_idx * pt;
            const uint off_start = (page_idx == page_start) ? (t_start - page_tok_base) : 0u;
            const uint off_end = (page_idx == page_end) ? (t_end - page_tok_base) : pt;

            ulong rec_base = grain_4o6kv_record_base(
                uint(phys_page), pt, off_start, p.num_kv_heads, hkv, D);

            for (uint off = off_start; off < off_end; ++off, rec_base += tok_stride_bytes) {
                float partial_dot = 0.0f;
                if (active_lane) {
                    const device uchar* k_rec = K_cache_raw + rec_base;
                    const uint k_u32 = uint(k_rec[data_off]) | (uint(k_rec[data_off + 1u]) << 8u) |
                                       (uint(k_rec[data_off + 2u]) << 16u) | (uint(k_rec[data_off + 3u]) << 24u);
                    const float k_sc = grain_fp8_e4m3_nonneg_to_float_x16384(k_rec[scale_off]);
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
                    const uint v_u32 = uint(v_rec[data_off]) | (uint(v_rec[data_off + 1u]) << 8u) |
                                       (uint(v_rec[data_off + 2u]) << 16u) | (uint(v_rec[data_off + 3u]) << 24u);
                    const float p_vs = p_val * grain_fp8_e4m3_nonneg_to_float_x16384(v_rec[scale_off]);
                    o0 = fma(o0, float4(alpha), float4(p_vs) * grain_fp4_4_scaled_f32(v_u32));
                    o1 = fma(o1, float4(alpha), float4(p_vs) * grain_fp4_4_scaled_f32(v_u32 >> 16u));
                }
                m_max = m_new;
            }
        }

        if (l_sum > 0.0f) {
            const float inv_l = v_sc_global / l_sum;
            o0 *= inv_l;
            o1 *= inv_l;
            if (lane == 0u) partial_lse[lse_idx] = m_max + log2(l_sum);
        } else {
            o0 = float4(0.0f);
            o1 = float4(0.0f);
            if (lane == 0u) partial_lse[lse_idx] = -INFINITY;
        }
        if (active_lane) {
            partial_O[po_base + d0]      = o0.x;
            partial_O[po_base + d0 + 1u] = o0.y;
            partial_O[po_base + d0 + 2u] = o0.z;
            partial_O[po_base + d0 + 3u] = o0.w;
            partial_O[po_base + d1]      = o1.x;
            partial_O[po_base + d1 + 1u] = o1.y;
            partial_O[po_base + d1 + 2u] = o1.z;
            partial_O[po_base + d1 + 3u] = o1.w;
        }
    }
}

// Split-KV combine reduction kernel: merges partial_O & base-2 partial_lse across
// num_splits into final BF16 O[B, H_q, D]. Writes 0.0 for inactive requests (all lse == -INF).
//
// Dispatch:
//   threadgroupsPerGrid   = (num_q_heads, B, 1)
//   threadsPerThreadgroup = (128, 1, 1)
[[kernel]] void paged_decode_combine(
    device const float* partial_O          [[buffer(0)]],
    device const float* partial_lse        [[buffer(1)]],
    device bfloat* O                       [[buffer(2)]],
    constant GrainPagedDecodeParams& p     [[buffer(3)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]])
{
    const uint hq = tgid.x;
    const uint b = tgid.y;
    if (b >= p.B || hq >= p.num_q_heads) {
        return;
    }

    const uint D = p.head_dim;
    const uint S = p.num_splits;
    const ulong o_base = grain_offset_2d(b, p.o_stride, hq * D);

    // Find max base-2 LSE across splits
    float max_lse = -INFINITY;
    for (uint s = 0; s < S; ++s) {
        const ulong idx = (ulong(b) * ulong(S) + ulong(s)) * ulong(p.num_q_heads) + ulong(hq);
        max_lse = max(max_lse, partial_lse[idx]);
    }

    if (!isfinite(max_lse)) {
        for (uint d = tid; d < D; d += 128u) {
            O[o_base + d] = bfloat(0.0f);
        }
        return;
    }

    for (uint d = tid; d < D; d += 128u) {
        float num = 0.0f;
        float den = 0.0f;
        for (uint s = 0; s < S; ++s) {
            const ulong idx = (ulong(b) * ulong(S) + ulong(s)) * ulong(p.num_q_heads) + ulong(hq);
            const float lse = partial_lse[idx];
            if (isfinite(lse)) {
                const float w = exp2(lse - max_lse);
                num = fma(w, partial_O[idx * ulong(D) + ulong(d)], num);
                den += w;
            }
        }
        O[o_base + d] = bfloat((den > 0.0f) ? (num / den) : 0.0f);
    }
}
