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

// Split-KV Paged GQA Decode (M=1 per request, B >= 1 batched requests, D <= 128).
// Uses base-2 (GRAIN_LOG2E) online FP32 softmax across physical paged KV planes.
//
// - Each simdgroup (32 lanes) owns 1 Q head (up to 4 elems/lane -> D <= 128).
// - 4 simdgroups/TG share 1 KV head when GQA=4.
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

    // Load Q[b, hq, 0..D) into 4 registers per lane (d = lane*4 + j, supports D <= 128)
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

    const float scale_log2 = p.sm_scale * GRAIN_LOG2E * (IsFP8 ? p.k_scale : 1.0f);
    const float v_scale = IsFP8 ? p.v_scale : 1.0f;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 o_acc = float4(0.0f);

    const device bfloat* K_bf16 = reinterpret_cast<device const bfloat*>(K_cache_raw);
    const device bfloat* V_bf16 = reinterpret_cast<device const bfloat*>(V_cache_raw);

    const ulong bt_base = grain_offset_2d(b, p.max_pages_per_seq, 0u);
    uint cached_page_idx = 0xFFFFFFFFu;
    int cached_phys_page = -1;

    for (uint t = t_start; t < t_end; ++t) {
        const uint page_idx = t / p.page_tokens;
        const uint page_off = t % p.page_tokens;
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
}

template [[host_name("paged_decode_bf16")]] kernel void paged_decode_impl<false>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device const int*, device float*, device float*,
    constant GrainPagedDecodeParams&, uint3, uint, uint);

template [[host_name("paged_decode_fp8")]] kernel void paged_decode_impl<true>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device const int*, device float*, device float*,
    constant GrainPagedDecodeParams&, uint3, uint, uint);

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
