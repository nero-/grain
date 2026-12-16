#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "grain/common.h"
#include "grain/abi/linear.h"

using namespace metal;
using namespace mpp::tensor_ops;

// Unpack 4 packed signed-int4b bytes (8 nibbles, two's complement [-8, 7]) into two 32-bit packed char4 words.
GRAIN_INLINE uint2 grain_unpack_s4_u32_to_u32x2(uint raw) {
    const uchar4 ub = as_type<uchar4>(raw);
    const char4 lo = as_type<char4>(uchar4(ub << 4u)) >> char4(4);
    const char4 hi = as_type<char4>(ub) >> char4(4);
    const char4 w0 = char4(lo.x, hi.x, lo.y, hi.y);
    const char4 w1 = char4(lo.z, hi.z, lo.w, hi.w);
    return uint2(as_type<uint>(w0), as_type<uint>(w1));
}

template <int TM, int TN, bool FullTile>
GRAIN_INLINE void grain_stage_qa8_group(
    threadgroup int8_t* tg_B,
    threadgroup float* tg_xs,
    threadgroup float* tg_xsum,
    threadgroup float* tg_ws,
    threadgroup float* tg_wb,
    device const uchar* B_q,
    device const float* X_scales,
    device const float* X_sums,
    device const half* W_scales,
    device const half* W_biases,
    uint m0,
    uint n0,
    uint g,
    uint tid,
    uint b_row_bytes,
    constant GrainQa8Params& p)
{
    // Unpack 1 group (64 K elements = 32 packed bytes/row) -> 2 chunks of 16B per row
    constexpr uint kTotalChunks = uint(TN) * 2u;
    GRAIN_UNROLL_FULL
    for (uint idx = tid; idx < kTotalChunks; idx += 128u) {
        const uint ln = idx >> 1u;
        const uint half_row = idx & 1u;
        const uint gn = n0 + ln;
        threadgroup uint4* dst16 = reinterpret_cast<threadgroup uint4*>(
            tg_B + ln * 64u + half_row * 32u);
        if (FullTile || gn < p.N) {
            const ulong b_off = grain_offset_2d(gn, b_row_bytes, g * 32u + half_row * 16u);
            const uint4 raw = *reinterpret_cast<device const uint4*>(B_q + b_off);
            const uint2 p0 = grain_unpack_s4_u32_to_u32x2(raw.x);
            const uint2 p1 = grain_unpack_s4_u32_to_u32x2(raw.y);
            const uint2 p2 = grain_unpack_s4_u32_to_u32x2(raw.z);
            const uint2 p3 = grain_unpack_s4_u32_to_u32x2(raw.w);
            dst16[0] = uint4(p0.x, p0.y, p1.x, p1.y);
            dst16[1] = uint4(p2.x, p2.y, p3.x, p3.y);
        } else {
            dst16[0] = uint4(0u);
            dst16[1] = uint4(0u);
        }
    }

    if (tid < uint(TM)) {
        const uint gm = m0 + tid;
        if (FullTile || gm < p.M) {
            const ulong x_off = grain_offset_2d(gm, p.num_groups, g);
            tg_xs[tid] = X_scales[x_off];
            tg_xsum[tid] = X_sums[x_off];
        } else {
            tg_xs[tid] = 0.0f;
            tg_xsum[tid] = 0.0f;
        }
    }
    if (tid < uint(TN)) {
        const uint gn = n0 + tid;
        if (FullTile || gn < p.N) {
            const ulong w_off = grain_offset_2d(gn, p.num_groups, g);
            tg_ws[tid] = float(W_scales[w_off]);
            tg_wb[tid] = float(W_biases[w_off]);
        } else {
            tg_ws[tid] = 0.0f;
            tg_wb[tid] = 0.0f;
        }
    }
}

// MLX PR #4802-style staged threadgroup-int8 NAX upgrade for existing QA8 signed INT4 g64 checkpoints.
// Zero checkpoint or pre-pass format change (exact same 8 buffer bindings as gemm_qa8.metal):
//   - Double-buffered threadgroup int8_t weight & scale staging (1 barrier per g=64 block)
//   - Executes Apple10 NAX int8_t x int8_t -> int32_t matmul2d per g=64 block
//   - Accumulates acc += (xs * ws) * float(dot_i32) + xsum * wb in FP32
//   - Handles arbitrary num_groups (including K = 2880 -> 45 groups).
//
// Required threadsPerThreadgroup = (128, 1, 1) (4 simdgroups).
template <int TM, int TN>
[[kernel]] void gemm_qa8_tgi8_impl(
    device int8_t* A_q            [[buffer(0)]],
    device uchar* B_q             [[buffer(1)]],
    device const float* X_scales  [[buffer(2)]],
    device const float* X_sums    [[buffer(3)]],
    device const half* W_scales   [[buffer(4)]],
    device const half* W_biases   [[buffer(5)]],
    device float* C_ptr           [[buffer(6)]],
    constant GrainQa8Params& p    [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    const uint m0 = tgid.y * uint(TM);
    const uint n0 = tgid.x * uint(TN);
    if (m0 >= p.M || n0 >= p.N) {
        return;
    }

    constexpr auto desc = matmul2d_descriptor(
        TM, TN, 64,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply);

    matmul2d<desc, execution_simdgroups<4>> op;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_q, dextents<int32_t, 2>(int(p.K), int(p.M)),
        array<int32_t, 2>{1, int(p.A_stride)});

    threadgroup int8_t tg_B0[TN * 64];
    threadgroup int8_t tg_B1[TN * 64];
    threadgroup float tg_xs0[TM];
    threadgroup float tg_xs1[TM];
    threadgroup float tg_xsum0[TM];
    threadgroup float tg_xsum1[TM];
    threadgroup float tg_ws0[TN];
    threadgroup float tg_ws1[TN];
    threadgroup float tg_wb0[TN];
    threadgroup float tg_wb1[TN];

    auto tgB0 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        tg_B0, dextents<int32_t, 2>(64, TN));
    auto tgB1 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        tg_B1, dextents<int32_t, 2>(64, TN));

    const uint num_groups = p.num_groups;
    const uint b_row_bytes = p.B_stride >> 1u;
    const bool interior = (m0 + uint(TM) <= p.M) && (n0 + uint(TN) <= p.N);

    constexpr uint16_t ACC_SLOTS = uint16_t((TM * TN) / 128);

    if (interior && num_groups >= 2u) {
        grain_stage_qa8_group<TM, TN, true>(
            tg_B0, tg_xs0, tg_xsum0, tg_ws0, tg_wb0,
            B_q, X_scales, X_sums, W_scales, W_biases,
            m0, n0, 0u, tid, b_row_bytes, p);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA0 = A.template slice<64, TM>(0, int(m0));
        auto cInt32 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tgB0), int32_t>();

        float acc[ACC_SLOTS];
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < ACC_SLOTS; ++i) {
            acc[i] = 0.0f;
        }

        uint g = 0u;
        const uint pair_end = num_groups & ~1u;
        for (; g < pair_end; g += 2u) {
            auto sA_even = A.template slice<64, TM>(int(g * 64u), int(m0));
            op.run(sA_even, tgB0, cInt32);
            GRAIN_UNROLL_FULL
            for (uint16_t i = 0; i < ACC_SLOTS; ++i) {
                if (grain_ct_valid(cInt32, i)) {
                    auto idx = cInt32.get_multidimensional_index(i);
                    const uint ln = uint(idx[0]);
                    const uint lm = uint(idx[1]);
                    acc[i] = fma(float(cInt32[i]), tg_xs0[lm] * tg_ws0[ln],
                                 fma(tg_xsum0[lm], tg_wb0[ln], acc[i]));
                }
            }
            grain_stage_qa8_group<TM, TN, true>(
                tg_B1, tg_xs1, tg_xsum1, tg_ws1, tg_wb1,
                B_q, X_scales, X_sums, W_scales, W_biases,
                m0, n0, g + 1u, tid, b_row_bytes, p);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto sA_odd = A.template slice<64, TM>(int((g + 1u) * 64u), int(m0));
            op.run(sA_odd, tgB1, cInt32);
            GRAIN_UNROLL_FULL
            for (uint16_t i = 0; i < ACC_SLOTS; ++i) {
                if (grain_ct_valid(cInt32, i)) {
                    auto idx = cInt32.get_multidimensional_index(i);
                    const uint ln = uint(idx[0]);
                    const uint lm = uint(idx[1]);
                    acc[i] = fma(float(cInt32[i]), tg_xs1[lm] * tg_ws1[ln],
                                 fma(tg_xsum1[lm], tg_wb1[ln], acc[i]));
                }
            }
            if (g + 2u < num_groups) {
                grain_stage_qa8_group<TM, TN, true>(
                    tg_B0, tg_xs0, tg_xsum0, tg_ws0, tg_wb0,
                    B_q, X_scales, X_sums, W_scales, W_biases,
                    m0, n0, g + 2u, tid, b_row_bytes, p);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (g < num_groups) {
            auto sA_last = A.template slice<64, TM>(int(g * 64u), int(m0));
            op.run(sA_last, tgB0, cInt32);
            GRAIN_UNROLL_FULL
            for (uint16_t i = 0; i < ACC_SLOTS; ++i) {
                if (grain_ct_valid(cInt32, i)) {
                    auto idx = cInt32.get_multidimensional_index(i);
                    const uint ln = uint(idx[0]);
                    const uint lm = uint(idx[1]);
                    acc[i] = fma(float(cInt32[i]), tg_xs0[lm] * tg_ws0[ln],
                                 fma(tg_xsum0[lm], tg_wb0[ln], acc[i]));
                }
            }
        }

        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < ACC_SLOTS; ++i) {
            if (grain_ct_valid(cInt32, i)) {
                auto idx = cInt32.get_multidimensional_index(i);
                const uint gn = n0 + uint(idx[0]);
                const uint gm = m0 + uint(idx[1]);
                C_ptr[grain_offset_2d(gm, p.C_stride, gn)] = acc[i];
            }
        }
    } else {
        auto sA0 = A.slice(0, int(m0));
        auto cInt32 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tgB0), int32_t>();

        float acc[ACC_SLOTS];
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < ACC_SLOTS; ++i) {
            acc[i] = 0.0f;
        }

        for (uint g = 0u; g < num_groups; ++g) {
            grain_stage_qa8_group<TM, TN, false>(
                tg_B0, tg_xs0, tg_xsum0, tg_ws0, tg_wb0,
                B_q, X_scales, X_sums, W_scales, W_biases,
                m0, n0, g, tid, b_row_bytes, p);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto sA = A.slice(int(g * 64u), int(m0));
            op.run(sA, tgB0, cInt32);
            GRAIN_UNROLL_FULL
            for (uint16_t i = 0; i < ACC_SLOTS; ++i) {
                if (grain_ct_valid(cInt32, i)) {
                    auto idx = cInt32.get_multidimensional_index(i);
                    const uint ln = uint(idx[0]);
                    const uint lm = uint(idx[1]);
                    acc[i] = fma(float(cInt32[i]), tg_xs0[lm] * tg_ws0[ln],
                                 fma(tg_xsum0[lm], tg_wb0[ln], acc[i]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < ACC_SLOTS; ++i) {
            if (grain_ct_valid(cInt32, i)) {
                auto idx = cInt32.get_multidimensional_index(i);
                const uint gn = n0 + uint(idx[0]);
                const uint gm = m0 + uint(idx[1]);
                if (gm < p.M && gn < p.N) {
                    C_ptr[grain_offset_2d(gm, p.C_stride, gn)] = acc[i];
                }
            }
        }
    }
}

template [[host_name("gemm_qa8_tgi8_32x32")]]  kernel void gemm_qa8_tgi8_impl<32, 32>(
    device int8_t*, device uchar*, device const float*, device const float*,
    device const half*, device const half*, device float*, constant GrainQa8Params&, uint2, uint);
template [[host_name("gemm_qa8_tgi8_64x32")]]  kernel void gemm_qa8_tgi8_impl<64, 32>(
    device int8_t*, device uchar*, device const float*, device const float*,
    device const half*, device const half*, device float*, constant GrainQa8Params&, uint2, uint);
template [[host_name("gemm_qa8_tgi8_64x64")]]  kernel void gemm_qa8_tgi8_impl<64, 64>(
    device int8_t*, device uchar*, device const float*, device const float*,
    device const half*, device const half*, device float*, constant GrainQa8Params&, uint2, uint);
template [[host_name("gemm_qa8_tgi8_128x64")]] kernel void gemm_qa8_tgi8_impl<128, 64>(
    device int8_t*, device uchar*, device const float*, device const float*,
    device const half*, device const half*, device float*, constant GrainQa8Params&, uint2, uint);
