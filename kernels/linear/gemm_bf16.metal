#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "grain/common.h"
#include "grain/abi/linear.h"

using namespace metal;
using namespace mpp::tensor_ops;

// Path 1: bfloat x bfloat -> float (NT layout: A[M, K], B[N, K], C[M, N])
// Required threadsPerThreadgroup = (128, 1, 1) (4 simdgroups).
template <int TM, int TN>
[[kernel]] void gemm_bf16_impl(
    device bfloat* A_ptr          [[buffer(0)]],
    device bfloat* B_ptr          [[buffer(1)]],
    device float* C_ptr           [[buffer(2)]],
    constant GrainGemmParams& p   [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]])
{
    const int m0 = int(tgid.y) * TM;
    const int n0 = int(tgid.x) * TN;
    if (m0 >= int(p.M) || n0 >= int(p.N)) {
        return;
    }

    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply);

    matmul2d<desc, execution_simdgroups<4>> op;

    auto A = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        A_ptr, dextents<int32_t, 2>(int(p.K), int(p.M)),
        array<int32_t, 2>{1, int(p.A_stride)});
    auto B = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        B_ptr, dextents<int32_t, 2>(int(p.K), int(p.N)),
        array<int32_t, 2>{1, int(p.B_stride)});
    auto C = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C_ptr, dextents<int32_t, 2>(int(p.N), int(p.M)),
        array<int32_t, 2>{1, int(p.C_stride)});

    if (m0 + TM <= int(p.M) && n0 + TN <= int(p.N)) {
        auto sA = A.slice<dynamic_extent, TM>(0, m0);
        auto sB = B.slice<dynamic_extent, TN>(0, n0);
        auto sC = C.slice<TN, TM>(n0, m0);
        op.run(sA, sB, sC);
    } else {
        auto sA = A.slice(0, m0);
        auto sB = B.slice(0, n0);
        auto sC = C.slice(n0, m0);
        op.run(sA, sB, sC);
    }
}

template [[host_name("gemm_bf16_32x32")]]  kernel void gemm_bf16_impl<32, 32>(
    device bfloat*, device bfloat*, device float*, constant GrainGemmParams&, uint2);
template [[host_name("gemm_bf16_64x32")]]  kernel void gemm_bf16_impl<64, 32>(
    device bfloat*, device bfloat*, device float*, constant GrainGemmParams&, uint2);
template [[host_name("gemm_bf16_64x64")]]  kernel void gemm_bf16_impl<64, 64>(
    device bfloat*, device bfloat*, device float*, constant GrainGemmParams&, uint2);
template [[host_name("gemm_bf16_128x64")]] kernel void gemm_bf16_impl<128, 64>(
    device bfloat*, device bfloat*, device float*, constant GrainGemmParams&, uint2);
