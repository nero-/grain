#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/attention.h"

using namespace metal;
using namespace mpp::tensor_ops;

GRAIN_INLINE float4 grain_flash_unpack_fp8_4(uchar4 raw) {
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

// NAX-Tiled Causal Flash Prefill (M >= 256 or arbitrary M, D <= 128, GQA=4).
// Uses MPPTensorOpsMatMul2d (`bfloat x bfloat -> float`) for both Q*K^T (32x32x128)
// and P*V (two 32x64x32 halves), with base-2 (GRAIN_LOG2E) online FP32 softmax.
//
// Supports:
//   - Both BF16 (`flash_prefill_nax_bf16`) and FP8 E4M3 (`flash_prefill_nax_fp8`) KV planes.
//   - Both contiguous KV (`is_paged == 0`) and paged KV (`is_paged == 1`, reading `block_table`).
//   - Chunked causal prefill via `q_offset` (row r attends to k <= q_offset + r).
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(M, 32), num_q_heads, 1)
//   threadsPerThreadgroup = (128, 1, 1) (requiredThreadsPerThreadgroup = 128)
template <bool IsFP8>
[[kernel]] void flash_prefill_nax_impl(
    device const bfloat* Q                 [[buffer(0)]],
    device const uchar* K_raw              [[buffer(1)]],
    device const uchar* V_raw              [[buffer(2)]],
    device const int* block_table          [[buffer(3)]], // [max_pages] when is_paged==1
    device bfloat* O                       [[buffer(4)]],
    constant GrainFlashPrefillParams& p    [[buffer(5)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const uint q_start = tgid.x * 32u;
    const uint hq = tgid.y;
    if (q_start >= p.M || hq >= p.num_q_heads) {
        return;
    }

    const uint D = p.head_dim;
    const uint gqa = p.num_q_heads / p.num_kv_heads;
    const uint hkv = hq / gqa;
    const uint q_tile_rows = min(32u, p.M - q_start);

    // Threadgroup staging (~22 KiB total, well inside 32 KiB Apple GPU budget):
    //   tg_Q  : [32, 128] bfloat (8 KiB)
    //   tg_KV : [32, 128] bfloat (8 KiB, reused for K then V per KV tile)
    //   tg_S  : [32, 32]  float  (4 KiB, Q*K^T scores)
    //   tg_P  : [32, 32]  bfloat (2 KiB, softmax weights for P*V)
    threadgroup bfloat tg_Q[32 * 128];
    threadgroup bfloat tg_KV[32 * 128];
    threadgroup float  tg_S[32 * 32];
    threadgroup bfloat tg_P[32 * 32];
    threadgroup float  tg_m[32];
    threadgroup float  tg_l[32];
    threadgroup float  tg_alpha[32];

    // 1) Load Q tile [32, 128] (zero-padded for r >= q_tile_rows and d >= D)
    for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
        const uint r = idx >> 7u;
        const uint d = idx & 127u;
        if (r < q_tile_rows && d < D) {
            tg_Q[idx] = Q[grain_offset_2d(q_start + r, p.q_stride, hq * D + d)];
        } else {
            tg_Q[idx] = bfloat(0.0f);
        }
    }
    if (tid < 32u) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // MatMul2d descriptors:
    //   QK: [32, 128] x [32, 128]^T -> [32, 32] float
    //   PV: [32, 32]  x [32, 64]    -> [32, 64] float (2 halves for D=128)
    constexpr auto desc_qk = matmul2d_descriptor(
        32, 32, 128,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 64, 32,
        /*transpose_left=*/false,
        /*transpose_right=*/false,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_Q, dextents<int32_t, 2>(128, 32));
    auto tKV = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_KV, dextents<int32_t, 2>(128, 32));
    auto tS  = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        tg_S, dextents<int32_t, 2>(32, 32));
    auto tP  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_P, dextents<int32_t, 2>(32, 32));

    auto tV_lo = tKV.slice(0, 0);
    auto tV_hi = tKV.slice(64, 0);
    auto cO_lo = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_lo), float>();
    auto cO_hi = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_hi), float>();
    GRAIN_UNROLL_FULL
    for (uint16_t i = 0; i < cO_lo.get_capacity(); ++i) {
        if (cO_lo.is_valid_element(i)) cO_lo[i] = 0.0f;
    }
    GRAIN_UNROLL_FULL
    for (uint16_t i = 0; i < cO_hi.get_capacity(); ++i) {
        if (cO_hi.is_valid_element(i)) cO_hi[i] = 0.0f;
    }

    const float scale_log2 = p.sm_scale * GRAIN_LOG2E * (IsFP8 ? p.k_scale : 1.0f);
    const float v_scale = IsFP8 ? p.v_scale : 1.0f;

    const device bfloat* K_bf16 = reinterpret_cast<device const bfloat*>(K_raw);
    const device bfloat* V_bf16 = reinterpret_cast<device const bfloat*>(V_raw);

    // Causal bound: max key position any query in this tile can see is q_offset + (q_start + q_tile_rows - 1)
    const uint max_q_pos = p.q_offset + q_start + q_tile_rows - 1u;
    const uint kv_end = min(p.kv_len, max_q_pos + 1u);

    for (uint k_start = 0; k_start < kv_end; k_start += 32u) {
        const uint k_tile_len = min(32u, kv_end - k_start);

        // 2) Stage K tile [32, 128] into tg_KV (128 threads x 8 vec4 loads = 1024 vec4s)
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
            const uint tk = idx >> 5u;
            const uint col0 = (idx & 31u) * 4u;
            float4 kv = float4(0.0f);
            if (tk < k_tile_len) {
                const uint k_pos = k_start + tk;
                ulong k_base = 0ull;
                bool valid_k = true;
                if (p.is_paged != 0u) {
                    const uint page_idx = k_pos / p.page_tokens;
                    const uint page_off = k_pos % p.page_tokens;
                    const int phys_page = block_table[page_idx];
                    if (phys_page < 0 || uint(phys_page) >= p.num_pages) {
                        valid_k = false;
                    } else {
                        k_base = (((ulong(uint(phys_page)) * ulong(p.page_tokens) + ulong(page_off))
                                   * ulong(p.num_kv_heads)) + ulong(hkv)) * ulong(D);
                    }
                } else {
                    k_base = grain_offset_2d(k_pos, p.k_stride, hkv * D);
                }
                if (valid_k) {
                    if constexpr (IsFP8) {
                        uchar4 kr(0u);
                        for (uint j = 0; j < 4u; ++j) {
                            if (col0 + j < D) kr[j] = K_raw[k_base + col0 + j];
                        }
                        kv = grain_flash_unpack_fp8_4(kr);
                    } else {
                        for (uint j = 0; j < 4u; ++j) {
                            if (col0 + j < D) kv[j] = float(K_bf16[k_base + col0 + j]);
                        }
                    }
                }
            }
            const uint dst = tk * 128u + col0;
            tg_KV[dst]      = bfloat(kv.x);
            tg_KV[dst + 1u] = bfloat(kv.y);
            tg_KV[dst + 2u] = bfloat(kv.z);
            tg_KV[dst + 3u] = bfloat(kv.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3) NAX Q * K^T -> tg_S[32, 32]
        auto cS = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKV), float>();
        op_qk.run(tQ, tKV, cS);
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4) Online base-2 FP32 softmax over 32 rows (4 simdgroups x 8 rows/simdgroup, 32 lanes = 32 cols!)
        for (uint r = simd_id; r < 32u; r += 4u) {
            const uint q_pos = p.q_offset + q_start + r;
            const uint k_pos = k_start + lane;
            const bool valid = (r < q_tile_rows) && (lane < k_tile_len) && (k_pos <= q_pos);
            const float score = valid ? (tg_S[r * 32u + lane] * scale_log2) : -INFINITY;

            const float row_max = simd_max(score);
            const float m_prev = tg_m[r];
            const float m_new = max(m_prev, row_max);

            float p_val = 0.0f;
            if (valid && isfinite(m_new)) {
                p_val = exp2(score - m_new);
            }
            const float row_sum = simd_sum(p_val);

            if (lane == 0u) {
                const float alpha = (isfinite(m_prev) && isfinite(m_new)) ? exp2(m_prev - m_new) : 0.0f;
                tg_alpha[r] = alpha;
                tg_l[r] = fma(tg_l[r], alpha, row_sum);
                tg_m[r] = m_new;
            }
            tg_P[r * 32u + lane] = bfloat(p_val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5) Rescale existing cO accumulators by tg_alpha[row]
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cO_lo.get_capacity(); ++i) {
            if (cO_lo.is_valid_element(i)) {
                const uint lm = uint(cO_lo.get_multidimensional_index(i)[1]);
                cO_lo[i] *= tg_alpha[lm];
            }
        }
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cO_hi.get_capacity(); ++i) {
            if (cO_hi.is_valid_element(i)) {
                const uint lm = uint(cO_hi.get_multidimensional_index(i)[1]);
                cO_hi[i] *= tg_alpha[lm];
            }
        }

        // 6) Stage V tile [32, 128] into tg_KV (reusing tg_KV!)
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
            const uint tk = idx >> 5u;
            const uint col0 = (idx & 31u) * 4u;
            float4 vv = float4(0.0f);
            if (tk < k_tile_len) {
                const uint k_pos = k_start + tk;
                ulong v_base = 0ull;
                bool valid_v = true;
                if (p.is_paged != 0u) {
                    const uint page_idx = k_pos / p.page_tokens;
                    const uint page_off = k_pos % p.page_tokens;
                    const int phys_page = block_table[page_idx];
                    if (phys_page < 0 || uint(phys_page) >= p.num_pages) {
                        valid_v = false;
                    } else {
                        v_base = (((ulong(uint(phys_page)) * ulong(p.page_tokens) + ulong(page_off))
                                   * ulong(p.num_kv_heads)) + ulong(hkv)) * ulong(D);
                    }
                } else {
                    v_base = grain_offset_2d(k_pos, p.v_stride, hkv * D);
                }
                if (valid_v) {
                    if constexpr (IsFP8) {
                        uchar4 vr(0u);
                        for (uint j = 0; j < 4u; ++j) {
                            if (col0 + j < D) vr[j] = V_raw[v_base + col0 + j];
                        }
                        vv = grain_flash_unpack_fp8_4(vr);
                    } else {
                        for (uint j = 0; j < 4u; ++j) {
                            if (col0 + j < D) vv[j] = float(V_bf16[v_base + col0 + j]);
                        }
                    }
                }
            }
            const uint dst = tk * 128u + col0;
            tg_KV[dst]      = bfloat(vv.x);
            tg_KV[dst + 1u] = bfloat(vv.y);
            tg_KV[dst + 2u] = bfloat(vv.z);
            tg_KV[dst + 3u] = bfloat(vv.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 7) NAX cO += P * V (two 32x64x32 slices covering D <= 128)
        op_pv.run(tP, tV_lo, cO_lo);
        if (D > 64u) {
            op_pv.run(tP, tV_hi, cO_hi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 8) Final normalization & store O[q_start..q_start+q_tile_rows, hq, 0..D)
    // Scatter normalized cooperative-tensor outputs directly into tg_Q[32, 128] as bfloat.
    GRAIN_UNROLL_FULL
    for (uint16_t i = 0; i < cO_lo.get_capacity(); ++i) {
        if (cO_lo.is_valid_element(i)) {
            const auto idx = cO_lo.get_multidimensional_index(i);
            const uint ln = uint(idx[0]);
            const uint lm = uint(idx[1]);
            const float l = tg_l[lm];
            tg_Q[lm * 128u + ln] = bfloat((l > 0.0f) ? (cO_lo[i] * (v_scale / l)) : 0.0f);
        }
    }
    if (D > 64u) {
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cO_hi.get_capacity(); ++i) {
            if (cO_hi.is_valid_element(i)) {
                const auto idx = cO_hi.get_multidimensional_index(i);
                const uint ln = uint(idx[0]) + 64u;
                const uint lm = uint(idx[1]);
                const float l = tg_l[lm];
                tg_Q[lm * 128u + ln] = bfloat((l > 0.0f) ? (cO_hi[i] * (v_scale / l)) : 0.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < q_tile_rows * 128u; idx += 128u) {
        const uint r = idx >> 7u;
        const uint d = idx & 127u;
        if (d < D) {
            O[grain_offset_2d(q_start + r, p.o_stride, hq * D + d)] = tg_Q[idx];
        }
    }
}

template [[host_name("flash_prefill_nax_bf16")]] kernel void flash_prefill_nax_impl<false>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device bfloat*, constant GrainFlashPrefillParams&,
    uint2, uint, uint, uint);

template [[host_name("flash_prefill_nax_fp8")]] kernel void flash_prefill_nax_impl<true>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const int*, device bfloat*, constant GrainFlashPrefillParams&,
    uint2, uint, uint, uint);

// Helper: resolve 64-bit physical byte offset of a 4o6kv head record (paged or contiguous).
GRAIN_INLINE bool grain_flash_4o6_rec_base(uint k_pos,
                                           uint hkv,
                                           uint head_bytes,
                                           uint kv_heads_stride,
                                           constant GrainFlashPrefillParams& p,
                                           device const int* block_table,
                                           thread ulong& out_base) {
    if (p.is_paged != 0u) {
        const uint page_idx = k_pos / p.page_tokens;
        const uint page_off = k_pos % p.page_tokens;
        const int phys_page = block_table[page_idx];
        if (phys_page < 0 || uint(phys_page) >= p.num_pages) {
            return false;
        }
        out_base = (((ulong(uint(phys_page)) * ulong(p.page_tokens) + ulong(page_off))
                     * ulong(p.num_kv_heads)) + ulong(hkv)) * ulong(head_bytes);
        return true;
    }
    out_base = (ulong(k_pos) * ulong(kv_heads_stride) + ulong(hkv)) * ulong(head_bytes);
    return true;
}

// Helper: cooperatively stage a [32, 128] slice (columns [d_half .. d_half+128)) of 4o6kv
// K or V into threadgroup bfloat memory using zero-LUT FP16 bit-identity decode.
GRAIN_INLINE void grain_flash_stage_4o6_slice(
    device const uchar* raw,
    device const int* block_table,
    threadgroup bfloat* tg_KV,
    uint tid,
    uint k_start,
    uint k_tile_len,
    uint d_half,
    uint hkv,
    uint D,
    uint data_bytes,
    uint head_bytes,
    uint kv_heads_stride,
    constant GrainFlashPrefillParams& p)
{
    for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint tk = idx >> 5u;
        const uint col_v4 = idx & 31u;
        const uint col0 = d_half + col_v4 * 4u;
        float4 v = float4(0.0f);
        if (tk < k_tile_len && col0 < D) {
            ulong rec_base = 0ull;
            if (grain_flash_4o6_rec_base(k_start + tk, hkv, head_bytes, kv_heads_stride, p, block_table, rec_base)) {
                const uint data_off = col0 >> 1u;
                const uint blk = col0 >> 4u;
                const ushort packed4 = ushort(uint(raw[rec_base + data_off]) |
                                              (uint(raw[rec_base + data_off + 1u]) << 8u));
                v = grain_unpack_4o6_4(packed4, raw[rec_base + data_bytes + blk]);
            }
        }
        const uint dst = tk * 128u + col_v4 * 4u;
        tg_KV[dst]      = bfloat(v.x);
        tg_KV[dst + 1u] = bfloat(v.y);
        tg_KV[dst + 2u] = bfloat(v.z);
        tg_KV[dst + 3u] = bfloat(v.w);
    }
}

// NAX-Tiled Causal Flash Prefill reading block-16 4o6kv K/V directly (paged or contiguous)!
// Supports D <= 128 (single-pass QK, 2-half PV) AND 128 < D <= 256 (e.g. D=256 Qwen4 QSA:
// 2-half QK accumulate + 4-half PV) inside the same 22.4 KiB threadgroup memory footprint!
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(M, 32), num_q_heads, 1)
//   threadsPerThreadgroup = (128, 1, 1) (requiredThreadsPerThreadgroup = 128)
[[kernel]] void flash_prefill_nax_4o6(
    device const bfloat* Q                 [[buffer(0)]],
    device const uchar* K_raw              [[buffer(1)]],
    device const uchar* V_raw              [[buffer(2)]],
    device const int* block_table          [[buffer(3)]], // [max_pages] when is_paged==1
    device bfloat* O                       [[buffer(4)]],
    constant GrainFlashPrefillParams& p    [[buffer(5)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const uint q_start = tgid.x * 32u;
    const uint hq = tgid.y;
    const uint D = p.head_dim;
    if (q_start >= p.M || hq >= p.num_q_heads || D == 0u || (D & 15u) != 0u) {
        return;
    }

    const uint gqa = p.num_q_heads / p.num_kv_heads;
    const uint hkv = hq / gqa;
    const uint q_tile_rows = min(32u, p.M - q_start);
    const uint data_bytes = D >> 1u;
    const uint head_bytes = grain_4o6kv_head_bytes(D);
    const uint k_heads_stride = (p.k_stride >= D) ? (p.k_stride / D) : p.num_kv_heads;
    const uint v_heads_stride = (p.v_stride >= D) ? (p.v_stride / D) : p.num_kv_heads;

    const float k_sc_global = (p.k_scale > 0.0f) ? p.k_scale : 1.0f;
    const float v_sc_global = (p.v_scale > 0.0f) ? p.v_scale : 1.0f;
    const float scale_log2 = p.sm_scale * GRAIN_LOG2E * k_sc_global;

    threadgroup bfloat tg_Q[32 * 128];
    threadgroup bfloat tg_KV[32 * 128];
    threadgroup float  tg_S[32 * 32];
    threadgroup bfloat tg_P[32 * 32];
    threadgroup float  tg_m[32];
    threadgroup float  tg_l[32];
    threadgroup float  tg_alpha[32];

    if (tid < 32u) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_alpha[tid] = 0.0f;
    }

    constexpr auto desc_qk = matmul2d_descriptor(
        32, 32, 128,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply);
    constexpr auto desc_qk_acc = matmul2d_descriptor(
        32, 32, 128,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 64, 32,
        /*transpose_left=*/false,
        /*transpose_right=*/false,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_qk_acc, execution_simdgroups<4>> op_qk_acc;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_Q, dextents<int32_t, 2>(128, 32));
    auto tKV = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_KV, dextents<int32_t, 2>(128, 32));
    auto tS  = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        tg_S, dextents<int32_t, 2>(32, 32));
    auto tP  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_P, dextents<int32_t, 2>(32, 32));

    auto tV_lo = tKV.slice(0, 0);
    auto tV_hi = tKV.slice(64, 0);

    const uint max_q_pos = p.q_offset + q_start + q_tile_rows - 1u;
    const uint kv_end = min(p.kv_len, max_q_pos + 1u);

    if (D <= 128u) {
        // Load Q tile [32, 128] once into tg_Q
        for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
            const uint r = idx >> 7u;
            const uint d = idx & 127u;
            tg_Q[idx] = (r < q_tile_rows && d < D)
                            ? Q[grain_offset_2d(q_start + r, p.q_stride, hq * D + d)]
                            : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cO_lo = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_lo), float>();
        auto cO_hi = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_hi), float>();
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cO_lo.get_capacity(); ++i) {
            if (cO_lo.is_valid_element(i)) cO_lo[i] = 0.0f;
        }
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cO_hi.get_capacity(); ++i) {
            if (cO_hi.is_valid_element(i)) cO_hi[i] = 0.0f;
        }

        for (uint k_start = 0u; k_start < kv_end; k_start += 32u) {
            const uint k_tile_len = min(32u, kv_end - k_start);

            grain_flash_stage_4o6_slice(
                K_raw, block_table, tg_KV, tid, k_start, k_tile_len, 0u,
                hkv, D, data_bytes, head_bytes, k_heads_stride, p);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto cS = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKV), float>();
            op_qk.run(tQ, tKV, cS);
            cS.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r = simd_id; r < 32u; r += 4u) {
                const uint q_pos = p.q_offset + q_start + r;
                const uint k_pos = k_start + lane;
                const bool valid = (r < q_tile_rows) && (lane < k_tile_len) && (k_pos <= q_pos);
                const float score = valid ? (tg_S[r * 32u + lane] * scale_log2) : -INFINITY;

                const float row_max = simd_max(score);
                const float m_prev = tg_m[r];
                const float m_new = max(m_prev, row_max);

                float p_val = 0.0f;
                if (valid && isfinite(m_new)) {
                    p_val = exp2(score - m_new);
                }
                const float row_sum = simd_sum(p_val);

                if (lane == 0u) {
                    const float alpha = (isfinite(m_prev) && isfinite(m_new)) ? exp2(m_prev - m_new) : 0.0f;
                    tg_alpha[r] = alpha;
                    tg_l[r] = fma(tg_l[r], alpha, row_sum);
                    tg_m[r] = m_new;
                }
                tg_P[r * 32u + lane] = bfloat(p_val);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            GRAIN_UNROLL_FULL
            for (uint16_t i = 0; i < cO_lo.get_capacity(); ++i) {
                if (cO_lo.is_valid_element(i)) {
                    const uint lm = uint(cO_lo.get_multidimensional_index(i)[1]);
                    cO_lo[i] *= tg_alpha[lm];
                }
            }
            GRAIN_UNROLL_FULL
            for (uint16_t i = 0; i < cO_hi.get_capacity(); ++i) {
                if (cO_hi.is_valid_element(i)) {
                    const uint lm = uint(cO_hi.get_multidimensional_index(i)[1]);
                    cO_hi[i] *= tg_alpha[lm];
                }
            }

            grain_flash_stage_4o6_slice(
                V_raw, block_table, tg_KV, tid, k_start, k_tile_len, 0u,
                hkv, D, data_bytes, head_bytes, v_heads_stride, p);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op_pv.run(tP, tV_lo, cO_lo);
            if (D > 64u) {
                op_pv.run(tP, tV_hi, cO_hi);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cO_lo.get_capacity(); ++i) {
            if (cO_lo.is_valid_element(i)) {
                const auto idx = cO_lo.get_multidimensional_index(i);
                const uint ln = uint(idx[0]);
                const uint lm = uint(idx[1]);
                const float l = tg_l[lm];
                tg_Q[lm * 128u + ln] = bfloat((l > 0.0f) ? (cO_lo[i] * (v_sc_global / l)) : 0.0f);
            }
        }
        if (D > 64u) {
            GRAIN_UNROLL_FULL
            for (uint16_t i = 0; i < cO_hi.get_capacity(); ++i) {
                if (cO_hi.is_valid_element(i)) {
                    const auto idx = cO_hi.get_multidimensional_index(i);
                    const uint ln = uint(idx[0]) + 64u;
                    const uint lm = uint(idx[1]);
                    const float l = tg_l[lm];
                    tg_Q[lm * 128u + ln] = bfloat((l > 0.0f) ? (cO_hi[i] * (v_sc_global / l)) : 0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < q_tile_rows * 128u; idx += 128u) {
            const uint r = idx >> 7u;
            const uint d = idx & 127u;
            if (d < D) {
                O[grain_offset_2d(q_start + r, p.o_stride, hq * D + d)] = tg_Q[idx];
            }
        }
    } else {
        // 128 < D <= 256 (e.g. D=256 Qwen4 QSA): 2-half QK accumulate + 4-half PV inside 22.4 KiB TG!
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cO_0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_lo), float>();
        auto cO_1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_hi), float>();
        auto cO_2 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_lo), float>();
        auto cO_3 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_hi), float>();
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cO_0.get_capacity(); ++i) {
            if (cO_0.is_valid_element(i)) cO_0[i] = 0.0f;
        }
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cO_1.get_capacity(); ++i) {
            if (cO_1.is_valid_element(i)) cO_1[i] = 0.0f;
        }
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cO_2.get_capacity(); ++i) {
            if (cO_2.is_valid_element(i)) cO_2[i] = 0.0f;
        }
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cO_3.get_capacity(); ++i) {
            if (cO_3.is_valid_element(i)) cO_3[i] = 0.0f;
        }

        for (uint k_start = 0u; k_start < kv_end; k_start += 32u) {
            const uint k_tile_len = min(32u, kv_end - k_start);

            // Half 0: Q[:, 0..128) * K[:, 0..128)^T -> cS
            for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
                const uint r = idx >> 7u;
                const uint d = idx & 127u;
                tg_Q[idx] = (r < q_tile_rows)
                                ? Q[grain_offset_2d(q_start + r, p.q_stride, hq * D + d)]
                                : bfloat(0.0f);
            }
            grain_flash_stage_4o6_slice(
                K_raw, block_table, tg_KV, tid, k_start, k_tile_len, 0u,
                hkv, D, data_bytes, head_bytes, k_heads_stride, p);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto cS = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKV), float>();
            op_qk.run(tQ, tKV, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Half 1: cS += Q[:, 128..D) * K[:, 128..D)^T -> tg_S
            for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
                const uint r = idx >> 7u;
                const uint d = 128u + (idx & 127u);
                tg_Q[idx] = (r < q_tile_rows && d < D)
                                ? Q[grain_offset_2d(q_start + r, p.q_stride, hq * D + d)]
                                : bfloat(0.0f);
            }
            grain_flash_stage_4o6_slice(
                K_raw, block_table, tg_KV, tid, k_start, k_tile_len, 128u,
                hkv, D, data_bytes, head_bytes, k_heads_stride, p);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op_qk_acc.run(tQ, tKV, cS);
            cS.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Online base-2 FP32 softmax
            for (uint r = simd_id; r < 32u; r += 4u) {
                const uint q_pos = p.q_offset + q_start + r;
                const uint k_pos = k_start + lane;
                const bool valid = (r < q_tile_rows) && (lane < k_tile_len) && (k_pos <= q_pos);
                const float score = valid ? (tg_S[r * 32u + lane] * scale_log2) : -INFINITY;

                const float row_max = simd_max(score);
                const float m_prev = tg_m[r];
                const float m_new = max(m_prev, row_max);

                float p_val = 0.0f;
                if (valid && isfinite(m_new)) {
                    p_val = exp2(score - m_new);
                }
                const float row_sum = simd_sum(p_val);

                if (lane == 0u) {
                    const float alpha = (isfinite(m_prev) && isfinite(m_new)) ? exp2(m_prev - m_new) : 0.0f;
                    tg_alpha[r] = alpha;
                    tg_l[r] = fma(tg_l[r], alpha, row_sum);
                    tg_m[r] = m_new;
                }
                tg_P[r * 32u + lane] = bfloat(p_val);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Rescale all 4 cO accumulators
            GRAIN_UNROLL_FULL
            for (uint16_t i = 0; i < cO_0.get_capacity(); ++i) {
                if (cO_0.is_valid_element(i)) cO_0[i] *= tg_alpha[uint(cO_0.get_multidimensional_index(i)[1])];
            }
            GRAIN_UNROLL_FULL
            for (uint16_t i = 0; i < cO_1.get_capacity(); ++i) {
                if (cO_1.is_valid_element(i)) cO_1[i] *= tg_alpha[uint(cO_1.get_multidimensional_index(i)[1])];
            }
            GRAIN_UNROLL_FULL
            for (uint16_t i = 0; i < cO_2.get_capacity(); ++i) {
                if (cO_2.is_valid_element(i)) cO_2[i] *= tg_alpha[uint(cO_2.get_multidimensional_index(i)[1])];
            }
            GRAIN_UNROLL_FULL
            for (uint16_t i = 0; i < cO_3.get_capacity(); ++i) {
                if (cO_3.is_valid_element(i)) cO_3[i] *= tg_alpha[uint(cO_3.get_multidimensional_index(i)[1])];
            }

            // V Half 0: columns [0..128)
            grain_flash_stage_4o6_slice(
                V_raw, block_table, tg_KV, tid, k_start, k_tile_len, 0u,
                hkv, D, data_bytes, head_bytes, v_heads_stride, p);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op_pv.run(tP, tV_lo, cO_0);
            op_pv.run(tP, tV_hi, cO_1);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // V Half 1: columns [128..D)
            grain_flash_stage_4o6_slice(
                V_raw, block_table, tg_KV, tid, k_start, k_tile_len, 128u,
                hkv, D, data_bytes, head_bytes, v_heads_stride, p);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op_pv.run(tP, tV_lo, cO_2);
            if (D > 192u) {
                op_pv.run(tP, tV_hi, cO_3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Normalize & store columns [0..128)
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cO_0.get_capacity(); ++i) {
            if (cO_0.is_valid_element(i)) {
                const auto idx = cO_0.get_multidimensional_index(i);
                const float l = tg_l[uint(idx[1])];
                tg_Q[uint(idx[1]) * 128u + uint(idx[0])] = bfloat((l > 0.0f) ? (cO_0[i] * (v_sc_global / l)) : 0.0f);
            }
        }
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cO_1.get_capacity(); ++i) {
            if (cO_1.is_valid_element(i)) {
                const auto idx = cO_1.get_multidimensional_index(i);
                const float l = tg_l[uint(idx[1])];
                tg_Q[uint(idx[1]) * 128u + uint(idx[0]) + 64u] = bfloat((l > 0.0f) ? (cO_1[i] * (v_sc_global / l)) : 0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < q_tile_rows * 128u; idx += 128u) {
            const uint r = idx >> 7u;
            const uint d = idx & 127u;
            O[grain_offset_2d(q_start + r, p.o_stride, hq * D + d)] = tg_Q[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Normalize & store columns [128..D)
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cO_2.get_capacity(); ++i) {
            if (cO_2.is_valid_element(i)) {
                const auto idx = cO_2.get_multidimensional_index(i);
                const float l = tg_l[uint(idx[1])];
                tg_Q[uint(idx[1]) * 128u + uint(idx[0])] = bfloat((l > 0.0f) ? (cO_2[i] * (v_sc_global / l)) : 0.0f);
            }
        }
        if (D > 192u) {
            GRAIN_UNROLL_FULL
            for (uint16_t i = 0; i < cO_3.get_capacity(); ++i) {
                if (cO_3.is_valid_element(i)) {
                    const auto idx = cO_3.get_multidimensional_index(i);
                    const float l = tg_l[uint(idx[1])];
                    tg_Q[uint(idx[1]) * 128u + uint(idx[0]) + 64u] = bfloat((l > 0.0f) ? (cO_3[i] * (v_sc_global / l)) : 0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < q_tile_rows * 128u; idx += 128u) {
            const uint r = idx >> 7u;
            const uint d = 128u + (idx & 127u);
            if (d < D) {
                O[grain_offset_2d(q_start + r, p.o_stride, hq * D + d)] = tg_Q[idx];
            }
        }
    }
}
