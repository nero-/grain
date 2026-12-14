#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "grain/common.h"
#include "grain/abi/linear.h"

using namespace metal;
using namespace mpp::tensor_ops;

// Path 8: MXFP8 (E4M3) x MXFP8 (E4M3) -> float (both operands carry UE8M0 block-32 scales).
// Honors transpose_left == false, transpose_right == true (NT [N, K]).
// Both A_stride and B_stride equal S_elems = align_up(K, 128); scale strides equal S_elems / 32.
// Required threadsPerThreadgroup = (128, 1, 1) (4 simdgroups).
template <int TM, int TN>
[[kernel]] void gemm_mxfp8_a8_impl(
    device uchar* A_data          [[buffer(0)]],
    device uchar* A_scales        [[buffer(1)]],
    device uchar* B_data          [[buffer(2)]],
    device uchar* B_scales        [[buffer(3)]],
    device float* C_ptr           [[buffer(4)]],
    constant GrainGemmParams& p   [[buffer(5)]],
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

    auto A_scale_plane = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(A_scales);
    auto A = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline,
                    tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        A_data, dextents<int32_t, 2>(int(p.K), int(p.M)),
        array<int32_t, 2>{1, int(p.A_stride)}, A_scale_plane);

    auto B_scale_plane = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(B_scales);
    auto B = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline,
                    tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        B_data, dextents<int32_t, 2>(int(p.K), int(p.N)),
        array<int32_t, 2>{1, int(p.B_stride)}, B_scale_plane);

    auto C = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C_ptr, dextents<int32_t, 2>(int(p.N), int(p.M)),
        array<int32_t, 2>{1, int(p.C_stride)});

    if (m0 + TM <= int(p.M) && n0 + TN <= int(p.N)) {
        auto sA = A.template slice<dynamic_extent, TM>(0, m0);
        auto sB = B.template slice<dynamic_extent, TN>(0, n0);
        auto sC = C.template slice<TN, TM>(n0, m0);
        op.run(sA, sB, sC);
    } else {
        auto sA = A.slice(0, m0);
        auto sB = B.slice(0, n0);
        auto sC = C.slice(n0, m0);
        op.run(sA, sB, sC);
    }
}

template [[host_name("gemm_mxfp8_a8_32x32")]]  kernel void gemm_mxfp8_a8_impl<32, 32>(
    device uchar*, device uchar*, device uchar*, device uchar*, device float*,
    constant GrainGemmParams&, uint2);
template [[host_name("gemm_mxfp8_a8_64x32")]]  kernel void gemm_mxfp8_a8_impl<64, 32>(
    device uchar*, device uchar*, device uchar*, device uchar*, device float*,
    constant GrainGemmParams&, uint2);
template [[host_name("gemm_mxfp8_a8_64x64")]]  kernel void gemm_mxfp8_a8_impl<64, 64>(
    device uchar*, device uchar*, device uchar*, device uchar*, device float*,
    constant GrainGemmParams&, uint2);
template [[host_name("gemm_mxfp8_a8_128x64")]] kernel void gemm_mxfp8_a8_impl<128, 64>(
    device uchar*, device uchar*, device uchar*, device uchar*, device float*,
    constant GrainGemmParams&, uint2);
