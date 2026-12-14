#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "grain/common.h"
#include "grain/abi/linear.h"

using namespace metal;
using namespace mpp::tensor_ops;

// Path 6A: half x MXFP4 (UE8M0 g32) using host-created multi-plane MTLTensor (tensor_handle)
// + per-row 2^e rescale in cooperative_tensor<float> epilogue.
// Honors transpose_left == false, transpose_right == true (NT [N, K]).
// Supports padded K (e.g. K = 2880 -> S_elems = 3072, scale_stride = 96 B).
// Required threadsPerThreadgroup = (128, 1, 1) (4 simdgroups).
template <int TM, int TN>
[[kernel]] void gemm_mxfp4_a16_handle_impl(
    tensor<device half, dextents<int32_t, 2>> A_tensor [[buffer(0)]],
    tensor<device metal_fp4_e2m1_format, dextents<int32_t, 2>, tensor_handle,
           tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>> B_tensor [[buffer(1)]],
    device const float* row_scales [[buffer(2)]],
    device float* C_ptr            [[buffer(3)]],
    constant GrainGemmParams& p    [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]])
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

    auto C = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C_ptr, dextents<int32_t, 2>(int(p.N), int(p.M)),
        array<int32_t, 2>{1, int(p.C_stride)});

    if (m0 + uint(TM) <= p.M && n0 + uint(TN) <= p.N) {
        auto sA = A_tensor.template slice<dynamic_extent, TM>(0, int(m0));
        auto sB = B_tensor.template slice<dynamic_extent, TN>(0, int(n0));
        auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
        op.run(sA, sB, cT);

        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (grain_ct_valid(cT, i)) {
                auto idx = cT.get_multidimensional_index(i);
                cT[i] *= row_scales[m0 + uint(idx[1])];
            }
        }
        auto mC = C.template slice<TN, TM>(int(n0), int(m0));
        cT.store(mC);
    } else {
        auto sA = A_tensor.slice(0, int(m0));
        auto sB = B_tensor.slice(0, int(n0));
        auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
        op.run(sA, sB, cT);

        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (grain_ct_valid(cT, i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gm = m0 + uint(idx[1]);
                if (gm < p.M) {
                    cT[i] *= row_scales[gm];
                }
            }
        }
        auto mC = C.slice(int(n0), int(m0));
        cT.store(mC);
    }
}

// Path 6B: half x MXFP4 (UE8M0 g32) using shader-inline multi-plane tensor_inline
// + tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>
// + per-row 2^e rescale in cooperative_tensor<float> epilogue.
// Explicit B_stride = S_elems = align_up(K, 256); scale plane stride MUST be S_elems / 32 B.
// Required threadsPerThreadgroup = (128, 1, 1) (4 simdgroups).
template <int TM, int TN>
[[kernel]] void gemm_mxfp4_a16_inline_impl(
    device half* A_ptr             [[buffer(0)]],
    device uchar* B_data           [[buffer(1)]],
    device uchar* B_scales         [[buffer(2)]],
    device const float* row_scales [[buffer(3)]],
    device float* C_ptr            [[buffer(4)]],
    constant GrainGemmParams& p    [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]])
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

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_ptr, dextents<int32_t, 2>(int(p.K), int(p.M)),
        array<int32_t, 2>{1, int(p.A_stride)});

    auto B_scale_plane = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(B_scales);
    auto B = tensor<device metal_fp4_e2m1_format, dextents<int32_t, 2>, tensor_inline,
                    tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        B_data, dextents<int32_t, 2>(int(p.K), int(p.N)),
        array<int32_t, 2>{1, int(p.B_stride)}, B_scale_plane);

    auto C = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C_ptr, dextents<int32_t, 2>(int(p.N), int(p.M)),
        array<int32_t, 2>{1, int(p.C_stride)});

    if (m0 + uint(TM) <= p.M && n0 + uint(TN) <= p.N) {
        auto sA = A.template slice<dynamic_extent, TM>(0, int(m0));
        auto sB = B.template slice<dynamic_extent, TN>(0, int(n0));
        auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
        op.run(sA, sB, cT);

        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (grain_ct_valid(cT, i)) {
                auto idx = cT.get_multidimensional_index(i);
                cT[i] *= row_scales[m0 + uint(idx[1])];
            }
        }
        auto mC = C.template slice<TN, TM>(int(n0), int(m0));
        cT.store(mC);
    } else {
        auto sA = A.slice(0, int(m0));
        auto sB = B.slice(0, int(n0));
        auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
        op.run(sA, sB, cT);

        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (grain_ct_valid(cT, i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gm = m0 + uint(idx[1]);
                if (gm < p.M) {
                    cT[i] *= row_scales[gm];
                }
            }
        }
        auto mC = C.slice(int(n0), int(m0));
        cT.store(mC);
    }
}

using BHandleType = tensor<device metal_fp4_e2m1_format, dextents<int32_t, 2>, tensor_handle,
                           tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>;

template [[host_name("gemm_mxfp4_a16_handle_32x32")]]  kernel void gemm_mxfp4_a16_handle_impl<32, 32>(
    tensor<device half, dextents<int32_t, 2>>, BHandleType, device const float*, device float*,
    constant GrainGemmParams&, uint2);
template [[host_name("gemm_mxfp4_a16_handle_64x32")]]  kernel void gemm_mxfp4_a16_handle_impl<64, 32>(
    tensor<device half, dextents<int32_t, 2>>, BHandleType, device const float*, device float*,
    constant GrainGemmParams&, uint2);
template [[host_name("gemm_mxfp4_a16_handle_64x64")]]  kernel void gemm_mxfp4_a16_handle_impl<64, 64>(
    tensor<device half, dextents<int32_t, 2>>, BHandleType, device const float*, device float*,
    constant GrainGemmParams&, uint2);
template [[host_name("gemm_mxfp4_a16_handle_128x64")]] kernel void gemm_mxfp4_a16_handle_impl<128, 64>(
    tensor<device half, dextents<int32_t, 2>>, BHandleType, device const float*, device float*,
    constant GrainGemmParams&, uint2);

template [[host_name("gemm_mxfp4_a16_inline_32x32")]]  kernel void gemm_mxfp4_a16_inline_impl<32, 32>(
    device half*, device uchar*, device uchar*, device const float*, device float*,
    constant GrainGemmParams&, uint2);
template [[host_name("gemm_mxfp4_a16_inline_64x32")]]  kernel void gemm_mxfp4_a16_inline_impl<64, 32>(
    device half*, device uchar*, device uchar*, device const float*, device float*,
    constant GrainGemmParams&, uint2);
template [[host_name("gemm_mxfp4_a16_inline_64x64")]]  kernel void gemm_mxfp4_a16_inline_impl<64, 64>(
    device half*, device uchar*, device uchar*, device const float*, device float*,
    constant GrainGemmParams&, uint2);
template [[host_name("gemm_mxfp4_a16_inline_128x64")]] kernel void gemm_mxfp4_a16_inline_impl<128, 64>(
    device half*, device uchar*, device uchar*, device const float*, device float*,
    constant GrainGemmParams&, uint2);
