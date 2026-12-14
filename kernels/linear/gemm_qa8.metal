#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "grain/common.h"
#include "grain/abi/linear.h"

using namespace metal;
using namespace mpp::tensor_ops;

// Path 4 (QA8): int8_t x int4b_format -> int32_t per-g64 MMA + FP32 affine epilogue.
// Honors VERDICT.md B1/B2/B3/B8:
//   - B1: Weights are pre-flipped q_s = q ^ 0x8 (signed int4b_format in [-8, 7]) with
//         exact bias shift B' = B + 8*S stored in W_biases_shifted.
//   - B2: Stages 4 groups per barrier (256 K elements) AND has an explicit remainder
//         loop for num_groups % 4 (handles K = 2880 -> 45 groups and K % 256 +/- 64!).
//   - B3: Consumes X_q, X_scales, X_sums produced by act_quant_int8_g64.
//   - B8: No early thread return before threadgroup_barrier.
//
// Required threadsPerThreadgroup = (128, 1, 1) (4 simdgroups).
template <int TM, int TN>
[[kernel]] void gemm_qa8_impl(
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
    auto B = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(
        B_q, dextents<int32_t, 2>(int(p.K), int(p.N)),
        array<int32_t, 2>{1, int(p.B_stride)});

    auto sA0 = A.slice(0, int(m0));
    auto sB0 = B.slice(0, int(n0));
    auto cInt32 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();

    constexpr uint16_t ACC_SLOTS = uint16_t((TM * TN) / 128 + 16);
    float acc[ACC_SLOTS];
    GRAIN_UNROLL_FULL
    for (uint16_t i = 0; i < cInt32.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }

    // Batch 4 groups (256 K elements) per threadgroup barrier pair -> 4x fewer sync stalls.
    threadgroup float tg_xs[4][TM];
    threadgroup float tg_xsum[4][TM];
    threadgroup float tg_ws[4][TN];
    threadgroup float tg_wb[4][TN];

    const uint num_groups = p.num_groups;
    const bool interior = (m0 + uint(TM) <= p.M) && (n0 + uint(TN) <= p.N);

    uint g_base = 0u;
    for (; g_base < num_groups; g_base += 4u) {
        const uint batch = min(4u, num_groups - g_base);

        // Cooperatively load `batch` groups of scales/sums/biases into threadgroup SRAM
        const uint total_m = batch * uint(TM);
        for (uint idx = tid; idx < total_m; idx += 128u) {
            const uint bg = idx / uint(TM);
            const uint lm = idx % uint(TM);
            const uint gm = m0 + lm;
            if (gm < p.M) {
                const ulong x_off = grain_offset_2d(gm, num_groups, g_base + bg);
                tg_xs[bg][lm] = X_scales[x_off];
                tg_xsum[bg][lm] = X_sums[x_off];
            } else {
                tg_xs[bg][lm] = 0.0f;
                tg_xsum[bg][lm] = 0.0f;
            }
        }
        const uint total_n = batch * uint(TN);
        for (uint idx = tid; idx < total_n; idx += 128u) {
            const uint bg = idx / uint(TN);
            const uint ln = idx % uint(TN);
            const uint gn = n0 + ln;
            if (gn < p.N) {
                const ulong w_off = grain_offset_2d(gn, num_groups, g_base + bg);
                tg_ws[bg][ln] = float(W_scales[w_off]);
                tg_wb[bg][ln] = float(W_biases[w_off]);
            } else {
                tg_ws[bg][ln] = 0.0f;
                tg_wb[bg][ln] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint bg = 0u; bg < batch; ++bg) {
            const int k_off = int((g_base + bg) * 64u);
            if (interior) {
                auto sA = A.template slice<64, TM>(k_off, int(m0));
                auto sB = B.template slice<64, TN>(k_off, int(n0));
                op.run(sA, sB, cInt32);
            } else {
                auto sA = A.slice(k_off, int(m0));
                auto sB = B.slice(k_off, int(n0));
                op.run(sA, sB, cInt32);
            }

            GRAIN_UNROLL_FULL
            for (uint16_t i = 0; i < cInt32.get_capacity(); ++i) {
                if (cInt32.is_valid_element(i)) {
                    auto idx = cInt32.get_multidimensional_index(i);
                    const uint ln = uint(idx[0]);
                    const uint lm = uint(idx[1]);
                    acc[i] = fma(float(cInt32[i]), tg_xs[bg][lm] * tg_ws[bg][ln],
                                 fma(tg_xsum[bg][lm], tg_wb[bg][ln], acc[i]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    GRAIN_UNROLL_FULL
    for (uint16_t i = 0; i < cInt32.get_capacity(); ++i) {
        if (cInt32.is_valid_element(i)) {
            auto idx = cInt32.get_multidimensional_index(i);
            const uint gn = n0 + uint(idx[0]);
            const uint gm = m0 + uint(idx[1]);
            if (gm < p.M && gn < p.N) {
                C_ptr[grain_offset_2d(gm, p.C_stride, gn)] = acc[i];
            }
        }
    }
}

template [[host_name("gemm_qa8_32x32")]]  kernel void gemm_qa8_impl<32, 32>(
    device int8_t*, device uchar*, device const float*, device const float*,
    device const half*, device const half*, device float*, constant GrainQa8Params&, uint2, uint);
template [[host_name("gemm_qa8_64x32")]]  kernel void gemm_qa8_impl<64, 32>(
    device int8_t*, device uchar*, device const float*, device const float*,
    device const half*, device const half*, device float*, constant GrainQa8Params&, uint2, uint);
template [[host_name("gemm_qa8_64x64")]]  kernel void gemm_qa8_impl<64, 64>(
    device int8_t*, device uchar*, device const float*, device const float*,
    device const half*, device const half*, device float*, constant GrainQa8Params&, uint2, uint);
template [[host_name("gemm_qa8_128x64")]] kernel void gemm_qa8_impl<128, 64>(
    device int8_t*, device uchar*, device const float*, device const float*,
    device const half*, device const half*, device float*, constant GrainQa8Params&, uint2, uint);
