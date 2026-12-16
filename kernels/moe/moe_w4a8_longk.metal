#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "grain/common.h"
#include "grain/abi/moe.h"

using namespace metal;
using namespace mpp::tensor_ops;

// Exact modular Z/256Z PQA8 UINT4 -> int8_t unpack (w_i8 = (q_u4 - z2) * s2 in [-119, 119]).
GRAIN_INLINE void grain_moe_pqa8_u32_to_f32x2(
    uint raw,
    uchar4 s2_v,
    uchar4 zs_v,
    thread float4& w0,
    thread float4& w1)
{
    const uchar4 ub = as_type<uchar4>(raw);
    const char4 lo = as_type<char4>((ub & uchar4(0x0Fu)) * s2_v - zs_v);
    const char4 hi = as_type<char4>((ub >> uchar4(4u)) * s2_v - zs_v);
    w0 = float4(char4(lo.x, hi.x, lo.y, hi.y));
    w1 = float4(char4(lo.z, hi.z, lo.w, hi.w));
}

GRAIN_INLINE uint2 grain_moe_pqa8_u32_to_u32x2(
    uint raw,
    uchar4 s2_v,
    uchar4 zs_v)
{
    const uchar4 ub = as_type<uchar4>(raw);
    const uchar4 lo = (ub & uchar4(0x0Fu)) * s2_v - zs_v;
    const uchar4 hi = (ub >> uchar4(4u)) * s2_v - zs_v;
    const uchar4 w0 = uchar4(lo.x, hi.x, lo.y, hi.y);
    const uchar4 w1 = uchar4(lo.z, hi.z, lo.w, hi.w);
    return uint2(as_type<uint>(w0), as_type<uint>(w1));
}

// GPU-indexed PQA8 MoE decode GEMV (`bfloat x PQA8` over contiguous `[E, N, B_stride/2]` weights).
// Supports both g=64 and g=128 and both FC1 (`a_row_map[r] = r / top_k`) and FC2 (`a_row_map[r] = r`).
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(N, 4), M * top_k, 1)
//   threadsPerThreadgroup = (128, 1, 1) (4 simdgroups, 1 output col N per simdgroup)
[[kernel]] void moe_w4a8_longk_decode(
    device const bfloat* A            [[buffer(0)]],
    device const uchar* W_packed      [[buffer(1)]],
    device const float* W_s1          [[buffer(2)]],
    device const uchar* W_s2          [[buffer(3)]],
    device const uchar* W_z2          [[buffer(4)]],
    device const bfloat* W_bias       [[buffer(5)]],
    device const int* expert_ids      [[buffer(6)]],
    device const int* a_row_map       [[buffer(7)]],
    device const float* A_scale       [[buffer(8)]], // unused by decode
    device float* C_out               [[buffer(9)]],
    constant GrainMoeGemmParams& p    [[buffer(10)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    (void)A_scale;
    const uint n = tgid.x * 4u + simd_id;
    const uint r = tgid.y;
    const uint total_rows = p.M * p.top_k;
    if (n >= p.N || r >= total_rows) {
        return;
    }

    const int e_i = simd_broadcast_first(expert_ids[r]);
    const int a_row_i = simd_broadcast_first(a_row_map[r]);
    if (e_i < 0 || uint(e_i) >= p.num_experts || a_row_i < 0) {
        if (lane == 0u) {
            C_out[grain_offset_2d(r, p.C_stride, n)] = 0.0f;
        }
        return;
    }

    const uint e = uint(e_i);
    const uint a_row = uint(a_row_i);
    const uint num_blocks = p.K / 32u;
    const uint b_row_bytes = p.B_stride >> 1u;
    const uint g_stride = (p.B_scale_stride > 0u) ? p.B_scale_stride : p.num_groups;
    const uint group_shift = (p.group_size == 128u) ? 2u : 1u; // blk is 32 elems -> /2 (g64) or /4 (g128)
    const ulong expert_row = ulong(e) * ulong(p.N) + ulong(n);
    const device uchar* W_row = W_packed + expert_row * ulong(b_row_bytes);
    const device uchar* S2_row = W_s2 + expert_row * ulong(g_stride);
    const device uchar* Z2_row = W_z2 + expert_row * ulong(g_stride);
    const device bfloat* A_row = A + ulong(a_row) * ulong(p.A_stride);

    float4 acc4 = float4(0.0f);
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        const uint4 raw = *reinterpret_cast<device const uint4*>(W_row + blk * 16u);

        const uint g = blk >> group_shift;
        const uchar s2 = S2_row[g];
        const uchar z2 = Z2_row[g];
        const uchar4 s2_v = uchar4(s2);
        const uchar4 zs_v = uchar4(uchar(z2 * s2));

        float4 w0, w1, w2, w3, w4, w5, w6, w7;
        grain_moe_pqa8_u32_to_f32x2(raw.x, s2_v, zs_v, w0, w1);
        grain_moe_pqa8_u32_to_f32x2(raw.y, s2_v, zs_v, w2, w3);
        grain_moe_pqa8_u32_to_f32x2(raw.z, s2_v, zs_v, w4, w5);
        grain_moe_pqa8_u32_to_f32x2(raw.w, s2_v, zs_v, w6, w7);

        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(A_row + blk * 32u);
        acc4 = fma(float4(x4[0]), w0, acc4);
        acc4 = fma(float4(x4[1]), w1, acc4);
        acc4 = fma(float4(x4[2]), w2, acc4);
        acc4 = fma(float4(x4[3]), w3, acc4);
        acc4 = fma(float4(x4[4]), w4, acc4);
        acc4 = fma(float4(x4[5]), w5, acc4);
        acc4 = fma(float4(x4[6]), w6, acc4);
        acc4 = fma(float4(x4[7]), w7, acc4);
    }

    const float lane_sum = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    float total = simd_sum(lane_sum);
    if (lane == 0u) {
        total *= W_s1[expert_row];
        if (p.has_bias != 0u) {
            total += float(W_bias[expert_row]);
        }
        C_out[grain_offset_2d(r, p.C_stride, n)] = total;
    }
}

GRAIN_INLINE void grain_moe_stage_pqa8_ab(
    threadgroup int8_t* dst_A,
    threadgroup int8_t* dst_B,
    device const int8_t* A,
    device const uchar* W_packed,
    device const uchar* W_s2,
    device const uchar* W_z2,
    const threadgroup uint* tg_arows,
    uint batch_m,
    uint n0,
    ulong expert_base_row,
    uint k_base,
    uint tid,
    uint a_stride,
    uint b_row_bytes,
    uint g_stride,
    uint group_shift,
    uint N,
    uint K)
{
    const uint ln = tid >> 1u;      // 0..63
    const uint half_row = tid & 1u; // 0..1 (32 elements per thread)
    const uint k_chunk = k_base + half_row * 32u;

    // Stage 32 int8_t activation elements (two uint4 loads)
    threadgroup uint4* dstA16 = reinterpret_cast<threadgroup uint4*>(
        dst_A + ln * 64u + half_row * 32u);
    if (ln < batch_m && k_chunk < K) {
        const uint ar = tg_arows[ln];
        const device uint4* srcA16 = reinterpret_cast<device const uint4*>(
            A + grain_offset_2d(ar, a_stride, k_chunk));
        dstA16[0] = srcA16[0];
        dstA16[1] = srcA16[1];
    } else {
        dstA16[0] = uint4(0u);
        dstA16[1] = uint4(0u);
    }

    // Stage 32 int8_t weights unpacked via pure-integer modular Z/256Z arithmetic
    threadgroup uint4* dstB16 = reinterpret_cast<threadgroup uint4*>(
        dst_B + ln * 64u + half_row * 32u);
    const uint gn = n0 + ln;
    if (gn < N && k_chunk < K) {
        const ulong expert_row = expert_base_row + ulong(gn);
        const uint g = k_chunk >> group_shift;
        const ulong g_off = expert_row * ulong(g_stride) + ulong(g);
        const uchar s2 = W_s2[g_off];
        const uchar z2 = W_z2[g_off];
        const uchar4 s2_v = uchar4(s2);
        const uchar4 zs_v = uchar4(uchar(z2 * s2));

        const ulong b_off = expert_row * ulong(b_row_bytes) + ulong(k_chunk >> 1u);
        const uint4 raw = *reinterpret_cast<device const uint4*>(W_packed + b_off);
        const uint2 p0 = grain_moe_pqa8_u32_to_u32x2(raw.x, s2_v, zs_v);
        const uint2 p1 = grain_moe_pqa8_u32_to_u32x2(raw.y, s2_v, zs_v);
        const uint2 p2 = grain_moe_pqa8_u32_to_u32x2(raw.z, s2_v, zs_v);
        const uint2 p3 = grain_moe_pqa8_u32_to_u32x2(raw.w, s2_v, zs_v);
        dstB16[0] = uint4(p0.x, p0.y, p1.x, p1.y);
        dstB16[1] = uint4(p2.x, p2.y, p3.x, p3.y);
    } else {
        dstB16[0] = uint4(0u);
        dstB16[1] = uint4(0u);
    }
}

// Per-expert grouped pure-integer long-K W4A8 (`PQA8`) MoE prefill kernel.
// Unpacks UINT4 -> int8_t in [-119, 119] into double-buffered threadgroup int8_t tiles
// (1 barrier per K-step), accumulates across the ENTIRE K dimension in ONE cooperative_tensor<int32_t>
// using Apple10 2x-rate `int8 x int8 -> int32` NAX matmul2d, and performs ONE FP32 epilogue rescale
// `C_out[r, n] = float(cAcc) * A_scale[a_row] * W_s1[e, n] (+ W_bias[e, n])`.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(N, 64), num_experts, 1)
//   threadsPerThreadgroup = (128, 1, 1) (4 simdgroups, requiredThreadsPerThreadgroup = 128)
[[kernel]] void moe_w4a8_longk_prefill(
    device const int8_t* A            [[buffer(0)]],
    device const uchar* W_packed      [[buffer(1)]],
    device const float* W_s1          [[buffer(2)]],
    device const uchar* W_s2          [[buffer(3)]],
    device const uchar* W_z2          [[buffer(4)]],
    device const bfloat* W_bias       [[buffer(5)]],
    device const int* expert_ids      [[buffer(6)]],
    device const int* a_row_map       [[buffer(7)]],
    device const float* A_scale       [[buffer(8)]],
    device float* C_out               [[buffer(9)]],
    constant GrainMoeGemmParams& p    [[buffer(10)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    const uint n0 = tgid.x * 64u;
    const uint e = tgid.y;
    const uint total_rows = p.M * p.top_k;
    if (n0 >= p.N || e >= p.num_experts) {
        return;
    }

    if (e == 0u) {
        for (uint r = 0u; r < total_rows; ++r) {
            const int eid = expert_ids[r];
            const int ar = a_row_map[r];
            if (eid < 0 || uint(eid) >= p.num_experts || ar < 0) {
                if (tid < 64u && (n0 + tid) < p.N) {
                    C_out[grain_offset_2d(r, p.C_stride, n0 + tid)] = 0.0f;
                }
            }
        }
    }

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    // Double-buffered int8_t tiles: 2 * (4 KiB + 4 KiB) = 16 KiB total TG SRAM -> 1 barrier / K-step!
    threadgroup int8_t tg_A0[64 * 64];
    threadgroup int8_t tg_B0[64 * 64];
    threadgroup int8_t tg_A1[64 * 64];
    threadgroup int8_t tg_B1[64 * 64];
    threadgroup uint   tg_rows[64];
    threadgroup uint   tg_arows[64];
    threadgroup uint   tg_sg_tot[2];

    auto tgA0 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        tg_A0, dextents<int32_t, 2>(64, 64));
    auto tgB0 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        tg_B0, dextents<int32_t, 2>(64, 64));
    auto tgA1 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        tg_A1, dextents<int32_t, 2>(64, 64));
    auto tgB1 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        tg_B1, dextents<int32_t, 2>(64, 64));

    const uint b_row_bytes = p.B_stride >> 1u;
    const uint g_stride = (p.B_scale_stride > 0u) ? p.B_scale_stride : p.num_groups;
    const uint group_shift = (p.group_size == 128u) ? 7u : 6u;
    const ulong expert_base_row = ulong(e) * ulong(p.N);
    const uint num_k_steps = grain_div_ceil_u32(p.K, 64u);

    uint scan_pos = 0u;
    while (scan_pos < total_rows) {
        uint batch_m = 0u;
        while (scan_pos < total_rows && batch_m < 64u) {
            const uint step_len = min(64u - batch_m, total_rows - scan_pos);
            bool match = false;
            int ar = -1;
            if (tid < step_len) {
                const uint r = scan_pos + tid;
                const int eid = expert_ids[r];
                ar = a_row_map[r];
                match = (eid == int(e)) && (ar >= 0);
            }
            const uint flag = match ? 1u : 0u;
            const uint sg_off = simd_prefix_exclusive_sum(flag);
            const uint sg_tot = simd_sum(flag);
            if (lane == 0u && simd_id < 2u) {
                tg_sg_tot[simd_id] = sg_tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint tot0 = tg_sg_tot[0];
            const uint tot1 = tg_sg_tot[1];
            if (flag != 0u) {
                const uint dst = batch_m + ((simd_id == 0u) ? 0u : tot0) + sg_off;
                tg_rows[dst] = scan_pos + tid;
                tg_arows[dst] = uint(ar);
            }
            batch_m += tot0 + tot1;
            scan_pos += step_len;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (batch_m == 0u) {
            break;
        }

        auto cAcc = op.template get_destination_cooperative_tensor<decltype(tgA0), decltype(tgB0), int32_t>();
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                cAcc[i] = 0;
            }
        }

        if (num_k_steps > 0u) {
            grain_moe_stage_pqa8_ab(
                tg_A0, tg_B0, A, W_packed, W_s2, W_z2, tg_arows, batch_m, n0, expert_base_row,
                0u, tid, p.A_stride, b_row_bytes, g_stride, group_shift, p.N, p.K);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint step = 0u; step < num_k_steps; ++step) {
                const uint cur = step & 1u;
                if (cur == 0u) {
                    op.run(tgA0, tgB0, cAcc);
                } else {
                    op.run(tgA1, tgB1, cAcc);
                }

                if (step + 1u < num_k_steps) {
                    const uint k_next = (step + 1u) * 64u;
                    if (cur == 0u) {
                        grain_moe_stage_pqa8_ab(
                            tg_A1, tg_B1, A, W_packed, W_s2, W_z2, tg_arows, batch_m, n0, expert_base_row,
                            k_next, tid, p.A_stride, b_row_bytes, g_stride, group_shift, p.N, p.K);
                    } else {
                        grain_moe_stage_pqa8_ab(
                            tg_A0, tg_B0, A, W_packed, W_s2, W_z2, tg_arows, batch_m, n0, expert_base_row,
                            k_next, tid, p.A_stride, b_row_bytes, g_stride, group_shift, p.N, p.K);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // Single FP32 epilogue rescale after entire K completes
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                auto idx = cAcc.get_multidimensional_index(i);
                const uint col = uint(idx[0]);
                const uint row_l = uint(idx[1]);
                const uint out_n = n0 + col;
                if (row_l < batch_m && out_n < p.N) {
                    const ulong erow = expert_base_row + ulong(out_n);
                    float val = float(cAcc[i]) * A_scale[tg_arows[row_l]] * W_s1[erow];
                    if (p.has_bias != 0u) {
                        val += float(W_bias[erow]);
                    }
                    C_out[grain_offset_2d(tg_rows[row_l], p.C_stride, out_n)] = val;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
