#include <metal_stdlib>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/attention.h"

using namespace metal;

GRAIN_INLINE float4 grain_extend_unpack_fp8_4(uchar4 raw) {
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

// Ragged / Chunk-Tile Paged GQA Extend (M = 2..256+, supports Mixed decode+prefill batches!).
// Zero KV gather: reads K/V directly from physical paged planes using per-row req_idx[row]
// and causal limit q_pos[row] (row attends to k in [0 .. min(q_pos[row] + 1, seq_lens[b]))).
// Inactive/padded rows (`req_idx[row] < 0` or `q_pos[row] < 0` or `seq_lens[b] <= 0`) cleanly
// write 0.0 to O[row, hq, :] without reading block_tables.
//
// 4 simdgroups/TG process 4 Q heads of the same query row (sharing 1 KV head when GQA=4)
// and stream tiled KV blocks via threadgroup memory so all 4 Q heads load K/V once!
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(num_q_heads, 4), M, 1)
//   threadsPerThreadgroup = (128, 1, 1)
template <bool IsFP8>
[[kernel]] void paged_extend_impl(
    device const bfloat* Q                 [[buffer(0)]],
    device const uchar* K_cache_raw        [[buffer(1)]],
    device const uchar* V_cache_raw        [[buffer(2)]],
    device const int* block_tables         [[buffer(3)]],
    device const int* seq_lens             [[buffer(4)]],
    device const int* req_idx              [[buffer(5)]], // [M] request index b (<0 inactive)
    device const int* q_pos                [[buffer(6)]], // [M] causal position of row (<0 inactive)
    device bfloat* O                       [[buffer(7)]],
    constant GrainPagedExtendParams& p     [[buffer(8)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const uint hq = tgid.x * 4u + simd_id;
    const uint row = tgid.y;
    const uint D = p.head_dim;

    // All 4 simdgroups in a TG share the exact same query row (hence same req_idx & q_pos)
    // so barriers inside the KV tile loop are 100% uniform across the threadgroup!
    if (row >= p.M) {
        return;
    }

    const int req_i = req_idx[row];
    const int pos_i = q_pos[row];
    const bool row_valid = (req_i >= 0) && (uint(req_i) < p.B) && (pos_i >= 0) && (p.page_tokens > 0u);
    const int slen_i = row_valid ? seq_lens[uint(req_i)] : 0;
    const uint kv_limit = (row_valid && slen_i > 0) ? min(uint(pos_i) + 1u, uint(slen_i)) : 0u;

    if (kv_limit == 0u) {
        if (hq < p.num_q_heads) {
            const ulong o_base = grain_offset_2d(row, p.o_stride, hq * D);
            for (uint d = lane; d < D; d += 32u) {
                O[o_base + d] = bfloat(0.0f);
            }
        }
        return;
    }

    const uint b = uint(req_i);
    const uint gqa = p.num_q_heads / p.num_kv_heads;
    const uint hq0 = tgid.x * 4u;
    const bool shared_hkv = (gqa >= 4u) && ((hq0 / gqa) == (min(hq0 + 3u, p.num_q_heads - 1u) / gqa));
    const uint hkv = (hq < p.num_q_heads) ? (hq / gqa) : 0u;

    const uint d0 = lane * 4u;
    float4 q_reg = float4(0.0f);
    if (hq < p.num_q_heads) {
        const ulong q_base = grain_offset_2d(row, p.q_stride, hq * D);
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
    }

    const float scale_log2 = p.sm_scale * GRAIN_LOG2E * (IsFP8 ? p.k_scale : 1.0f);
    const float v_scale = IsFP8 ? p.v_scale : 1.0f;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 o_acc = float4(0.0f);

    const device bfloat* K_bf16 = reinterpret_cast<device const bfloat*>(K_cache_raw);
    const device bfloat* V_bf16 = reinterpret_cast<device const bfloat*>(V_cache_raw);
    const ulong bt_base = grain_offset_2d(b, p.max_pages_per_seq, 0u);

    // Fast path: all 4 simdgroups share 1 KV head -> cooperatively stage BK=16 tokens in TG memory!
    // TG memory: 16 * 128 * 2 bytes * 2 (K + V) = 8 KiB.
    threadgroup bfloat tg_K[16 * 128];
    threadgroup bfloat tg_V[16 * 128];

    if (shared_hkv && D <= 128u) {
        const uint hkv_tg = hq0 / gqa;
        for (uint k_start = 0; k_start < kv_limit; k_start += 16u) {
            const uint tile_len = min(16u, kv_limit - k_start);

            // 128 threads cooperatively load tile_len x D elements of K and V
            const uint total_v4 = tile_len * 32u; // 32 vec4s per token
            for (uint idx = tid; idx < total_v4; idx += 128u) {
                const uint tk = idx >> 5u;
                const uint col_v4 = idx & 31u;
                const uint col0 = col_v4 * 4u;
                const uint k_pos = k_start + tk;
                const uint page_idx = k_pos / p.page_tokens;
                const uint page_off = k_pos % p.page_tokens;
                const int phys_page = block_tables[bt_base + page_idx];

                float4 kv = float4(0.0f);
                float4 vv = float4(0.0f);
                if (phys_page >= 0 && uint(phys_page) < p.num_pages) {
                    const ulong kv_base =
                        (((ulong(uint(phys_page)) * ulong(p.page_tokens) + ulong(page_off))
                          * ulong(p.num_kv_heads)) + ulong(hkv_tg)) * ulong(D);
                    if constexpr (IsFP8) {
                        uchar4 kr(0u), vr(0u);
                        for (uint j = 0; j < 4u; ++j) {
                            if (col0 + j < D) {
                                kr[j] = K_cache_raw[kv_base + col0 + j];
                                vr[j] = V_cache_raw[kv_base + col0 + j];
                            }
                        }
                        kv = grain_extend_unpack_fp8_4(kr);
                        vv = grain_extend_unpack_fp8_4(vr);
                    } else {
                        for (uint j = 0; j < 4u; ++j) {
                            if (col0 + j < D) {
                                kv[j] = float(K_bf16[kv_base + col0 + j]);
                                vv[j] = float(V_bf16[kv_base + col0 + j]);
                            }
                        }
                    }
                }
                const uint tg_off = tk * 128u + col0;
                tg_K[tg_off]      = bfloat(kv.x);
                tg_K[tg_off + 1u] = bfloat(kv.y);
                tg_K[tg_off + 2u] = bfloat(kv.z);
                tg_K[tg_off + 3u] = bfloat(kv.w);
                tg_V[tg_off]      = bfloat(vv.x);
                tg_V[tg_off + 1u] = bfloat(vv.y);
                tg_V[tg_off + 2u] = bfloat(vv.z);
                tg_V[tg_off + 3u] = bfloat(vv.w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (hq < p.num_q_heads) {
                for (uint tk = 0; tk < tile_len; ++tk) {
                    const uint tg_off = tk * 128u + d0;
                    const float4 k_reg = float4(
                        float(tg_K[tg_off]),
                        float(tg_K[tg_off + 1u]),
                        float(tg_K[tg_off + 2u]),
                        float(tg_K[tg_off + 3u]));
                    const float4 v_reg = float4(
                        float(tg_V[tg_off]),
                        float(tg_V[tg_off + 1u]),
                        float(tg_V[tg_off + 2u]),
                        float(tg_V[tg_off + 3u]));

                    const float score_log2 = simd_sum(dot(q_reg, k_reg)) * scale_log2;
                    const float m_new = max(m_max, score_log2);
                    const float alpha = (m_max == -INFINITY) ? 0.0f : exp2(m_max - m_new);
                    const float p_val = exp2(score_log2 - m_new);
                    l_sum = fma(l_sum, alpha, p_val);
                    o_acc = fma(o_acc, float4(alpha), float4(p_val) * v_reg);
                    m_max = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (hq < p.num_q_heads) {
        // General fallback when GQA < 4 (different simdgroups map to different KV heads)
        uint cached_page_idx = 0xFFFFFFFFu;
        int cached_phys_page = -1;
        for (uint k_pos = 0; k_pos < kv_limit; ++k_pos) {
            const uint page_idx = k_pos / p.page_tokens;
            const uint page_off = k_pos % p.page_tokens;
            if (page_idx != cached_page_idx) {
                cached_page_idx = page_idx;
                cached_phys_page = block_tables[bt_base + page_idx];
            }
            if (cached_phys_page < 0 || uint(cached_phys_page) >= p.num_pages) {
                continue;
            }
            const ulong kv_base =
                (((ulong(uint(cached_phys_page)) * ulong(p.page_tokens) + ulong(page_off))
                  * ulong(p.num_kv_heads)) + ulong(hkv)) * ulong(D);

            float4 k_reg = float4(0.0f);
            float4 v_reg = float4(0.0f);
            if constexpr (IsFP8) {
                uchar4 kr(0u), vr(0u);
                for (uint j = 0; j < 4u; ++j) {
                    if (d0 + j < D) {
                        kr[j] = K_cache_raw[kv_base + d0 + j];
                        vr[j] = V_cache_raw[kv_base + d0 + j];
                    }
                }
                k_reg = grain_extend_unpack_fp8_4(kr);
                v_reg = grain_extend_unpack_fp8_4(vr);
            } else {
                for (uint j = 0; j < 4u; ++j) {
                    if (d0 + j < D) {
                        k_reg[j] = float(K_bf16[kv_base + d0 + j]);
                        v_reg[j] = float(V_bf16[kv_base + d0 + j]);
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

    if (hq < p.num_q_heads) {
        const float inv_l = (l_sum > 0.0f) ? (v_scale / l_sum) : 0.0f;
        o_acc *= inv_l;
        const ulong o_base = grain_offset_2d(row, p.o_stride, hq * D);
        for (uint j = 0; j < 4u; ++j) {
            if (d0 + j < D) {
                O[o_base + d0 + j] = bfloat(o_acc[j]);
            }
        }
    }
}

template [[host_name("paged_extend_bf16")]] kernel void paged_extend_impl<false>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device const int*, device const int*, device const int*,
    device bfloat*, constant GrainPagedExtendParams&, uint2, uint, uint, uint);

template [[host_name("paged_extend_fp8")]] kernel void paged_extend_impl<true>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device const int*, device const int*, device const int*,
    device bfloat*, constant GrainPagedExtendParams&, uint2, uint, uint, uint);
