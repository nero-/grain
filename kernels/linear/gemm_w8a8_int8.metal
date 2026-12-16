#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "grain/common.h"
#include "grain/abi/linear.h"

using namespace metal;
using namespace mpp::tensor_ops;

// Long-K W8A8 INT8: unbroken dynamic_extent int8_t x int8_t -> int32_t NAX matmul2d
// with fused FP32 epilogue: C[m, n] = float(cAcc[m, n]) * A_scale[m] * B_scale[n].
// NT layout: A_q[M, A_stride], B_q[N, B_stride], C[M, C_stride].
// Requires K % 32 == 0, A_stride = align_up(K, 128), B_stride = align_up(K, 128).
// Required threadsPerThreadgroup = (128, 1, 1) (4 simdgroups).
template <int TM, int TN>
[[kernel]] void gemm_w8a8_int8_impl(
    device int8_t* A_q            [[buffer(0)]],
    device int8_t* B_q            [[buffer(1)]],
    device const float* A_scale   [[buffer(2)]],
    device const float* B_scale   [[buffer(3)]],
    device float* C_ptr           [[buffer(4)]],
    constant GrainGemmParams& p   [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]])
{
    const uint m0 = tgid.y * uint(TM);
    const uint n0 = tgid.x * uint(TN);
    if (m0 >= p.M || n0 >= p.N) {
        return;
    }

    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply);

    matmul2d<desc, execution_simdgroups<4>> op;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_q, dextents<int32_t, 2>(int(p.K), int(p.M)),
        array<int32_t, 2>{1, int(p.A_stride)});
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_q, dextents<int32_t, 2>(int(p.K), int(p.N)),
        array<int32_t, 2>{1, int(p.B_stride)});

    if (m0 + uint(TM) <= p.M && n0 + uint(TN) <= p.N) {
        auto sA = A.template slice<dynamic_extent, TM>(0, int(m0));
        auto sB = B.template slice<dynamic_extent, TN>(0, int(n0));
        auto cAcc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
        op.run(sA, sB, cAcc);

        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                auto idx = cAcc.get_multidimensional_index(i);
                const uint gn = n0 + uint(idx[0]);
                const uint gm = m0 + uint(idx[1]);
                C_ptr[grain_offset_2d(gm, p.C_stride, gn)] =
                    float(cAcc[i]) * A_scale[gm] * B_scale[gn];
            }
        }
    } else {
        auto sA = A.slice(0, int(m0));
        auto sB = B.slice(0, int(n0));
        auto cAcc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
        op.run(sA, sB, cAcc);

        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                auto idx = cAcc.get_multidimensional_index(i);
                const uint gn = n0 + uint(idx[0]);
                const uint gm = m0 + uint(idx[1]);
                if (gm < p.M && gn < p.N) {
                    C_ptr[grain_offset_2d(gm, p.C_stride, gn)] =
                        float(cAcc[i]) * A_scale[gm] * B_scale[gn];
                }
            }
        }
    }
}

template [[host_name("gemm_w8a8_int8_32x32")]]  kernel void gemm_w8a8_int8_impl<32, 32>(
    device int8_t*, device int8_t*, device const float*, device const float*,
    device float*, constant GrainGemmParams&, uint2);
template [[host_name("gemm_w8a8_int8_64x32")]]  kernel void gemm_w8a8_int8_impl<64, 32>(
    device int8_t*, device int8_t*, device const float*, device const float*,
    device float*, constant GrainGemmParams&, uint2);
template [[host_name("gemm_w8a8_int8_64x64")]]  kernel void gemm_w8a8_int8_impl<64, 64>(
    device int8_t*, device int8_t*, device const float*, device const float*,
    device float*, constant GrainGemmParams&, uint2);
template [[host_name("gemm_w8a8_int8_128x64")]] kernel void gemm_w8a8_int8_impl<128, 64>(
    device int8_t*, device int8_t*, device const float*, device const float*,
    device float*, constant GrainGemmParams&, uint2);
