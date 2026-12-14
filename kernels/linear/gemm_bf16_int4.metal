#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/linear.h"

using namespace metal;
using namespace mpp::tensor_ops;

// Path 5A: Direct bfloat x int4b_format -> float per-g64 MMA.
// Computes per-group activation row sums on the fly in threadgroup memory (zero pre-pass).
// Weights are signed int4b_format (q_s = q ^ 0x8) with shifted bias B' = B + 8*S.
// Required threadsPerThreadgroup = (128, 1, 1) (4 simdgroups).
template <int TM, int TN>
[[kernel]] void gemm_bf16_int4_direct_impl(
    device bfloat* A_ptr          [[buffer(0)]],
    device uchar* B_q             [[buffer(1)]],
    device const half* W_scales   [[buffer(2)]],
    device const half* W_biases   [[buffer(3)]],
    device float* C_ptr           [[buffer(4)]],
    constant GrainQa8Params& p    [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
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

    auto A = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        A_ptr, dextents<int32_t, 2>(int(p.K), int(p.M)),
        array<int32_t, 2>{1, int(p.A_stride)});
    auto B = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(
        B_q, dextents<int32_t, 2>(int(p.K), int(p.N)),
        array<int32_t, 2>{1, int(p.B_stride)});

    auto sA0 = A.slice(0, int(m0));
    auto sB0 = B.slice(0, int(n0));
    auto cGroup = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto cAcc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    GRAIN_UNROLL_FULL
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) {
            cAcc[i] = 0.0f;
        }
    }

    threadgroup float tg_xsum[TM];
    threadgroup float tg_ws[TN];
    threadgroup float tg_wb[TN];

    const uint num_groups = p.num_groups;
    for (uint g = 0; g < num_groups; ++g) {
        const uint k_base = g * 64u;

        // 4 simdgroups compute per-row sums of A[m0..m0+TM, k_base..k_base+64)
        for (uint lm = simd_id; lm < uint(TM); lm += 4u) {
            const uint gm = m0 + lm;
            float s = 0.0f;
            if (gm < p.M) {
                const ulong a_off = grain_offset_2d(gm, p.A_stride, k_base + lane * 2u);
                s = float(A_ptr[a_off]) + float(A_ptr[a_off + 1u]);
            }
            float row_sum = simd_sum(s);
            if (lane == 0u) {
                tg_xsum[lm] = row_sum;
            }
        }
        for (uint ln = tid; ln < uint(TN); ln += 128u) {
            const uint gn = n0 + ln;
            if (gn < p.N) {
                const ulong w_off = grain_offset_2d(gn, num_groups, g);
                tg_ws[ln] = float(W_scales[w_off]);
                tg_wb[ln] = float(W_biases[w_off]);
            } else {
                tg_ws[ln] = 0.0f;
                tg_wb[ln] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = A.slice(int(k_base), int(m0));
        auto sB = B.slice(int(k_base), int(n0));
        op.run(sA, sB, cGroup);

        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (cAcc.is_valid_element(i)) {
                auto idx = cAcc.get_multidimensional_index(i);
                const uint ln = uint(idx[0]);
                const uint lm = uint(idx[1]);
                cAcc[i] += cGroup[i] * tg_ws[ln] + tg_xsum[lm] * tg_wb[ln];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto C = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C_ptr, dextents<int32_t, 2>(int(p.N), int(p.M)),
        array<int32_t, 2>{1, int(p.C_stride)});
    auto mC = C.slice(int(n0), int(m0));
    cAcc.store(mC);
}

// Path 5B: Threadgroup-dequantized bfloat x bfloat -> float over K chunks of 64.
// Unpacks signed int4b_format weights via hardware metal::unpack<float>, applies
// w = S * q_s + B' into threadgroup bfloat[TN x 64], and feeds bfloat x bfloat -> float MMA.
// Required threadsPerThreadgroup = (128, 1, 1) (4 simdgroups).
template <int TM, int TN>
[[kernel]] void gemm_bf16_int4_tgdequant_impl(
    device bfloat* A_ptr          [[buffer(0)]],
    device uchar* B_q             [[buffer(1)]],
    device const half* W_scales   [[buffer(2)]],
    device const half* W_biases   [[buffer(3)]],
    device float* C_ptr           [[buffer(4)]],
    constant GrainQa8Params& p    [[buffer(5)]],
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
        matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<desc, execution_simdgroups<4>> op;

    auto A = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        A_ptr, dextents<int32_t, 2>(int(p.K), int(p.M)),
        array<int32_t, 2>{1, int(p.A_stride)});

    threadgroup bfloat tg_B[TN * 64];
    auto tgB_tensor = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_B, dextents<int32_t, 2>(64, TN));

    auto sA0 = A.slice(0, int(m0));
    auto cAcc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tgB_tensor), float>();
    GRAIN_UNROLL_FULL
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) {
            cAcc[i] = 0.0f;
        }
    }

    const uint num_groups = p.num_groups;
    const uint b_row_bytes = p.B_stride / 2u;
    // Each chunk is 16 elements (8 bytes); TN rows x 4 chunks/row = TN * 4 chunks total.
    const uint total_chunks = uint(TN) * 4u;

    for (uint g = 0; g < num_groups; ++g) {
        const uint k_base = g * 64u;
        for (uint chunk = tid; chunk < total_chunks; chunk += 128u) {
            const uint ln = chunk >> 2u;
            const uint c_in_row = chunk & 3u;
            const uint gn = n0 + ln;
            const uint dst_base = ln * 64u + c_in_row * 16u;

            if (gn < p.N) {
                const ulong w_off = grain_offset_2d(gn, num_groups, g);
                const float ws = float(W_scales[w_off]);
                const float wb = float(W_biases[w_off]);
                const ulong b_byte_off = grain_offset_2d(gn, b_row_bytes, k_base / 2u + c_in_row * 8u);
                const ulong raw_u64 = *reinterpret_cast<device const ulong*>(B_q + b_byte_off);
                const packed_vec<uchar, 8> raw_bytes = as_type<packed_vec<uchar, 8>>(raw_u64);
                const vec<float, 16> qv = grain_unpack_int4_16<float>(raw_bytes);
                GRAIN_UNROLL_FULL
                for (uint j = 0; j < 16u; ++j) {
                    tg_B[dst_base + j] = bfloat(fma(qv[j], ws, wb));
                }
            } else {
                GRAIN_UNROLL_FULL
                for (uint j = 0; j < 16u; ++j) {
                    tg_B[dst_base + j] = bfloat(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = A.slice(int(k_base), int(m0));
        op.run(sA, tgB_tensor, cAcc);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto C = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C_ptr, dextents<int32_t, 2>(int(p.N), int(p.M)),
        array<int32_t, 2>{1, int(p.C_stride)});
    auto mC = C.slice(int(n0), int(m0));
    cAcc.store(mC);
}

template [[host_name("gemm_bf16_int4_direct_32x32")]]  kernel void gemm_bf16_int4_direct_impl<32, 32>(
    device bfloat*, device uchar*, device const half*, device const half*, device float*,
    constant GrainQa8Params&, uint2, uint, uint, uint);
template [[host_name("gemm_bf16_int4_direct_64x32")]]  kernel void gemm_bf16_int4_direct_impl<64, 32>(
    device bfloat*, device uchar*, device const half*, device const half*, device float*,
    constant GrainQa8Params&, uint2, uint, uint, uint);
template [[host_name("gemm_bf16_int4_direct_64x64")]]  kernel void gemm_bf16_int4_direct_impl<64, 64>(
    device bfloat*, device uchar*, device const half*, device const half*, device float*,
    constant GrainQa8Params&, uint2, uint, uint, uint);
template [[host_name("gemm_bf16_int4_direct_128x64")]] kernel void gemm_bf16_int4_direct_impl<128, 64>(
    device bfloat*, device uchar*, device const half*, device const half*, device float*,
    constant GrainQa8Params&, uint2, uint, uint, uint);

template [[host_name("gemm_bf16_int4_tgdequant_32x32")]]  kernel void gemm_bf16_int4_tgdequant_impl<32, 32>(
    device bfloat*, device uchar*, device const half*, device const half*, device float*,
    constant GrainQa8Params&, uint2, uint);
template [[host_name("gemm_bf16_int4_tgdequant_64x32")]]  kernel void gemm_bf16_int4_tgdequant_impl<64, 32>(
    device bfloat*, device uchar*, device const half*, device const half*, device float*,
    constant GrainQa8Params&, uint2, uint);
template [[host_name("gemm_bf16_int4_tgdequant_64x64")]]  kernel void gemm_bf16_int4_tgdequant_impl<64, 64>(
    device bfloat*, device uchar*, device const half*, device const half*, device float*,
    constant GrainQa8Params&, uint2, uint);
template [[host_name("gemm_bf16_int4_tgdequant_128x64")]] kernel void gemm_bf16_int4_tgdequant_impl<128, 64>(
    device bfloat*, device uchar*, device const half*, device const half*, device float*,
    constant GrainQa8Params&, uint2, uint);
