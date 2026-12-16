#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "grain/common.h"
#include "grain/abi/linear.h"

using namespace metal;
using namespace mpp::tensor_ops;

// Pure-integer progressive UINT4 -> int8_t unpack (QServe two-level math):
//   w_i8 = int8_t((int(q_u4) - int(z2)) * int(s2)) in [-119, 119]
// In Z/256Z modular arithmetic, uchar(q_u4) * uchar(s2) - uchar(z2 * s2) is bit-exact
// to int8_t((int(q_u4) - int(z2)) * int(s2)) whenever the true value lies in [-128, 127].
// Unpacks 4 packed bytes (8 UINT4 nibbles) into two 32-bit packed char4 words.
GRAIN_INLINE uint2 grain_unpack_pqa8_u32_to_u32x2(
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

// Software-pipelined prefetch payload for 1 chunk per thread (TN == 64, BK == 64 -> 128 chunks = 128 threads).
struct Pqa8Prefetch1 {
    uint4 raw;
    uchar s2;
    uchar z2;
};

GRAIN_INLINE Pqa8Prefetch1 grain_prefetch_pqa8_64x64(
    device const uchar* B_q,
    device const uchar* B_s2,
    device const uchar* B_z2,
    uint n0,
    uint k_base,
    uint tid,
    uint b_row_bytes,
    uint group_shift,
    uint num_groups)
{
    const uint ln = tid >> 1u;
    const uint half_row = tid & 1u;
    const uint gn = n0 + ln;
    const uint k_chunk = k_base + half_row * 32u;
    const uint g = k_chunk >> group_shift;
    const ulong g_off = grain_offset_2d(gn, num_groups, g);
    const ulong b_off = grain_offset_2d(gn, b_row_bytes, k_chunk >> 1u);
    Pqa8Prefetch1 pf;
    pf.raw = *reinterpret_cast<device const uint4*>(B_q + b_off);
    pf.s2 = B_s2[g_off];
    pf.z2 = B_z2[g_off];
    return pf;
}

GRAIN_INLINE void grain_commit_pqa8_64x64(
    threadgroup int8_t* dst,
    const thread Pqa8Prefetch1& pf,
    uint tid)
{
    const uint ln = tid >> 1u;
    const uint half_row = tid & 1u;
    threadgroup uint4* dst16 = reinterpret_cast<threadgroup uint4*>(
        dst + ln * 64u + half_row * 32u);
    const uchar4 s2_v = uchar4(pf.s2);
    const uchar4 zs_v = uchar4(uchar(pf.z2 * pf.s2));
    const uint2 p0 = grain_unpack_pqa8_u32_to_u32x2(pf.raw.x, s2_v, zs_v);
    const uint2 p1 = grain_unpack_pqa8_u32_to_u32x2(pf.raw.y, s2_v, zs_v);
    const uint2 p2 = grain_unpack_pqa8_u32_to_u32x2(pf.raw.z, s2_v, zs_v);
    const uint2 p3 = grain_unpack_pqa8_u32_to_u32x2(pf.raw.w, s2_v, zs_v);
    dst16[0] = uint4(p0.x, p0.y, p1.x, p1.y);
    dst16[1] = uint4(p2.x, p2.y, p3.x, p3.y);
}

// General cooperative unpack of one [TN, BK] tile of UINT4 progressive weights into threadgroup int8_t dst.
template <int TN, int BK, bool FullTile>
GRAIN_INLINE void grain_stage_pqa8_tile(
    threadgroup int8_t* dst,
    device const uchar* B_q,
    device const uchar* B_s2,
    device const uchar* B_z2,
    uint n0,
    uint k_base,
    uint tid,
    uint b_row_bytes,
    uint group_shift,
    constant GrainPqa8Params& p)
{
    constexpr uint kChunksPerRow = uint(BK) / 32u;
    constexpr uint kTotalChunks = uint(TN) * kChunksPerRow;

    GRAIN_UNROLL_FULL
    for (uint idx = tid; idx < kTotalChunks; idx += 128u) {
        const uint ln = idx / kChunksPerRow;
        const uint c_in_row = idx % kChunksPerRow;
        const uint gn = n0 + ln;
        const uint k_chunk = k_base + c_in_row * 32u;
        threadgroup uint4* dst16 = reinterpret_cast<threadgroup uint4*>(
            dst + ln * uint(BK) + c_in_row * 32u);

        if (FullTile || (gn < p.N && k_chunk < p.K)) {
            const uint g = k_chunk >> group_shift;
            const ulong g_off = grain_offset_2d(gn, p.num_groups, g);
            const uchar s2 = B_s2[g_off];
            const uchar z2 = B_z2[g_off];
            const uchar4 s2_v = uchar4(s2);
            const uchar4 zs_v = uchar4(uchar(z2 * s2));

            const ulong b_off = grain_offset_2d(gn, b_row_bytes, k_chunk >> 1u);
            const uint4 raw = *reinterpret_cast<device const uint4*>(B_q + b_off);
            const uint2 p0 = grain_unpack_pqa8_u32_to_u32x2(raw.x, s2_v, zs_v);
            const uint2 p1 = grain_unpack_pqa8_u32_to_u32x2(raw.y, s2_v, zs_v);
            const uint2 p2 = grain_unpack_pqa8_u32_to_u32x2(raw.z, s2_v, zs_v);
            const uint2 p3 = grain_unpack_pqa8_u32_to_u32x2(raw.w, s2_v, zs_v);
            dst16[0] = uint4(p0.x, p0.y, p1.x, p1.y);
            dst16[1] = uint4(p2.x, p2.y, p3.x, p3.y);
        } else {
            dst16[0] = uint4(0u);
            dst16[1] = uint4(0u);
        }
    }
}

// PQA8: Long-K Progressive W4A8 (QServe two-level UINT4 -> int8_t in [-119, 119]).
// Keeps accumulation in ONE cooperative_tensor<int32_t> across the ENTIRE K dimension
// (mode::multiply_accumulate) with ZERO float math inside K, software-pipelined device
// prefetch overlapped with NAX MMA + double-buffered threadgroup int8_t staging (1 barrier
// per K-step), and ONE single FP32 epilogue rescale C[m, n] = float(cAcc[m, n]) * A_scale[m] * B_s1[n].
//
// Required threadsPerThreadgroup = (128, 1, 1) (4 simdgroups).
template <int TM, int TN, int BK>
[[kernel]] void gemm_w4a8_longk_impl(
    device int8_t* A_q            [[buffer(0)]],
    device const uchar* B_q       [[buffer(1)]],
    device const float* A_scale   [[buffer(2)]],
    device const float* B_s1      [[buffer(3)]],
    device const uchar* B_s2      [[buffer(4)]],
    device const uchar* B_z2      [[buffer(5)]],
    device float* C_ptr           [[buffer(6)]],
    constant GrainPqa8Params& p   [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    const uint m0 = tgid.y * uint(TM);
    const uint n0 = tgid.x * uint(TN);
    if (m0 >= p.M || n0 >= p.N) {
        return;
    }

    constexpr auto desc = matmul2d_descriptor(
        TM, TN, BK,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<desc, execution_simdgroups<4>> op;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_q, dextents<int32_t, 2>(int(p.K), int(p.M)),
        array<int32_t, 2>{1, int(p.A_stride)});

    threadgroup int8_t tg_B0[TN * BK];
    threadgroup int8_t tg_B1[TN * BK];
    auto tgB0 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        tg_B0, dextents<int32_t, 2>(BK, TN));
    auto tgB1 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        tg_B1, dextents<int32_t, 2>(BK, TN));

    const uint b_row_bytes = p.B_stride >> 1u;
    const uint group_shift = (p.group_size == 128u) ? 7u : 6u;
    const uint full_steps = p.K / uint(BK);
    const bool has_k_tail = (full_steps * uint(BK)) < p.K;
    const bool interior_mn = (m0 + uint(TM) <= p.M) && (n0 + uint(TN) <= p.N);

    if (interior_mn && full_steps >= 2u) {
        // Fast path: interior tile with static slice<BK, TM>, unrolled 2-step double buffer
        grain_stage_pqa8_tile<TN, BK, true>(
            tg_B0, B_q, B_s2, B_z2, n0, 0u, tid, b_row_bytes, group_shift, p);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA0 = A.template slice<BK, TM>(0, int(m0));
        auto cAcc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tgB0), int32_t>();
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                cAcc[i] = 0;
            }
        }

        uint step = 0u;
        const uint pair_end = full_steps & ~1u;
        for (; step < pair_end; step += 2u) {
            const uint k0 = step * uint(BK);
            const uint k1 = k0 + uint(BK);
            const uint k2 = k1 + uint(BK);

            if constexpr (TN == 64 && BK == 64) {
                // Software-pipelined: issue device loads for step 2t+1 BEFORE NAX MMA on step 2t
                // so UMA/L2 read latency overlaps with Apple10 NAX execution!
                const Pqa8Prefetch1 pf1 = grain_prefetch_pqa8_64x64(
                    B_q, B_s2, B_z2, n0, k1, tid, b_row_bytes, group_shift, p.num_groups);
                auto sA_even = A.template slice<BK, TM>(int(k0), int(m0));
                op.run(sA_even, tgB0, cAcc);
                grain_commit_pqa8_64x64(tg_B1, pf1, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const bool has_next_full = (step + 2u < full_steps);
                Pqa8Prefetch1 pf2;
                if (has_next_full) {
                    pf2 = grain_prefetch_pqa8_64x64(
                        B_q, B_s2, B_z2, n0, k2, tid, b_row_bytes, group_shift, p.num_groups);
                }
                auto sA_odd = A.template slice<BK, TM>(int(k1), int(m0));
                op.run(sA_odd, tgB1, cAcc);
                if (has_next_full) {
                    grain_commit_pqa8_64x64(tg_B0, pf2, tid);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                } else if (has_k_tail) {
                    grain_stage_pqa8_tile<TN, BK, false>(
                        tg_B0, B_q, B_s2, B_z2, n0, k2, tid, b_row_bytes, group_shift, p);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                auto sA_even = A.template slice<BK, TM>(int(k0), int(m0));
                op.run(sA_even, tgB0, cAcc);
                grain_stage_pqa8_tile<TN, BK, true>(
                    tg_B1, B_q, B_s2, B_z2, n0, k1, tid, b_row_bytes, group_shift, p);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto sA_odd = A.template slice<BK, TM>(int(k1), int(m0));
                op.run(sA_odd, tgB1, cAcc);
                if (step + 2u < full_steps) {
                    grain_stage_pqa8_tile<TN, BK, true>(
                        tg_B0, B_q, B_s2, B_z2, n0, k2, tid, b_row_bytes, group_shift, p);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                } else if (has_k_tail) {
                    grain_stage_pqa8_tile<TN, BK, false>(
                        tg_B0, B_q, B_s2, B_z2, n0, k2, tid, b_row_bytes, group_shift, p);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // Handle odd full step (e.g. K = 2880 with BK = 64 -> 45 full steps)
        if (step < full_steps) {
            const uint k_last = step * uint(BK);
            auto sA_last = A.template slice<BK, TM>(int(k_last), int(m0));
            op.run(sA_last, tgB0, cAcc);
            if (has_k_tail) {
                grain_stage_pqa8_tile<TN, BK, false>(
                    tg_B1, B_q, B_s2, B_z2, n0, k_last + uint(BK), tid, b_row_bytes, group_shift, p);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto sA_tail = A.slice(int(k_last + uint(BK)), int(m0));
                op.run(sA_tail, tgB1, cAcc);
            }
        } else if (has_k_tail) {
            auto sA_tail = A.slice(int(full_steps * uint(BK)), int(m0));
            op.run(sA_tail, tgB0, cAcc);
        }

        // Single FP32 epilogue rescale after entire K completes
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                auto idx = cAcc.get_multidimensional_index(i);
                const uint gn = n0 + uint(idx[0]);
                const uint gm = m0 + uint(idx[1]);
                C_ptr[grain_offset_2d(gm, p.C_stride, gn)] =
                    float(cAcc[i]) * A_scale[gm] * B_s1[gn];
            }
        }
    } else {
        // Boundary tile or short K path
        const uint num_steps = grain_div_ceil_u32(p.K, uint(BK));
        grain_stage_pqa8_tile<TN, BK, false>(
            tg_B0, B_q, B_s2, B_z2, n0, 0u, tid, b_row_bytes, group_shift, p);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA0 = A.slice(0, int(m0));
        auto cAcc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tgB0), int32_t>();
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                cAcc[i] = 0;
            }
        }

        for (uint step = 0u; step < num_steps; ++step) {
            const uint cur = step & 1u;
            const uint k_cur = step * uint(BK);
            const uint next_step = step + 1u;

            auto sA = A.slice(int(k_cur), int(m0));
            if (cur == 0u) {
                op.run(sA, tgB0, cAcc);
            } else {
                op.run(sA, tgB1, cAcc);
            }

            if (next_step < num_steps) {
                if (cur == 0u) {
                    grain_stage_pqa8_tile<TN, BK, false>(
                        tg_B1, B_q, B_s2, B_z2, n0, next_step * uint(BK),
                        tid, b_row_bytes, group_shift, p);
                } else {
                    grain_stage_pqa8_tile<TN, BK, false>(
                        tg_B0, B_q, B_s2, B_z2, n0, next_step * uint(BK),
                        tid, b_row_bytes, group_shift, p);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                auto idx = cAcc.get_multidimensional_index(i);
                const uint gn = n0 + uint(idx[0]);
                const uint gm = m0 + uint(idx[1]);
                if (gm < p.M && gn < p.N) {
                    C_ptr[grain_offset_2d(gm, p.C_stride, gn)] =
                        float(cAcc[i]) * A_scale[gm] * B_s1[gn];
                }
            }
        }
    }
}

template [[host_name("gemm_w4a8_longk_32x32")]]  kernel void gemm_w4a8_longk_impl<32, 32, 64>(
    device int8_t*, device const uchar*, device const float*, device const float*,
    device const uchar*, device const uchar*, device float*, constant GrainPqa8Params&, uint2, uint);
template [[host_name("gemm_w4a8_longk_64x32")]]  kernel void gemm_w4a8_longk_impl<64, 32, 64>(
    device int8_t*, device const uchar*, device const float*, device const float*,
    device const uchar*, device const uchar*, device float*, constant GrainPqa8Params&, uint2, uint);
template [[host_name("gemm_w4a8_longk_64x64")]]  kernel void gemm_w4a8_longk_impl<64, 64, 64>(
    device int8_t*, device const uchar*, device const float*, device const float*,
    device const uchar*, device const uchar*, device float*, constant GrainPqa8Params&, uint2, uint);
template [[host_name("gemm_w4a8_longk_128x64")]] kernel void gemm_w4a8_longk_impl<128, 64, 64>(
    device int8_t*, device const uchar*, device const float*, device const float*,
    device const uchar*, device const uchar*, device float*, constant GrainPqa8Params&, uint2, uint);
template [[host_name("gemm_w4a8_longk_64x64_bk128")]]  kernel void gemm_w4a8_longk_impl<64, 64, 128>(
    device int8_t*, device const uchar*, device const float*, device const float*,
    device const uchar*, device const uchar*, device float*, constant GrainPqa8Params&, uint2, uint);
template [[host_name("gemm_w4a8_longk_128x64_bk128")]] kernel void gemm_w4a8_longk_impl<128, 64, 128>(
    device int8_t*, device const uchar*, device const float*, device const float*,
    device const uchar*, device const uchar*, device float*, constant GrainPqa8Params&, uint2, uint);
