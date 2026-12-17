#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/linear.h"

using namespace metal;
using namespace mpp::tensor_ops;

// Exact UE8M0 byte -> bfloat power-of-two scale (zero conversion for e in [1..254]):
// bfloat has identical 8-bit exponent (bias 127) to FP32 at bits [14:7].
//   e in [1..254] -> as_type<bfloat>(ushort(uint(e) << 7u)) == 2^(e - 127)
//   e == 0        -> as_type<bfloat>(ushort(0x0040u))        == 2^-127 (bfloat subnormal)
GRAIN_INLINE bfloat grain_ue8m0_to_bfloat_fast(uchar e) {
    return as_type<bfloat>(select(ushort(uint(e) << 7u), ushort(0x0040u), e == uchar(0u)));
}

// Hardware-accelerated <metal_packed_numeric> unpack of 8 FP8 E4M3 bytes (ulong) into two
// bfloat4 vectors scaled by exact UE8M0 bfloat power-of-two scale.
GRAIN_INLINE void grain_unpack_mxfp8_8_bf16(ulong raw8,
                                            bfloat sc_bf,
                                            threadgroup bfloat4* dst4) {
    const packed_vec<uchar, 8> bytes = as_type<packed_vec<uchar, 8>>(raw8);
    const vec<bfloat, 8> u = grain_unpack_fp8_e4m3_8<bfloat>(bytes);
    const bfloat4 v0 = bfloat4(u[0], u[1], u[2], u[3]) * sc_bf;
    const bfloat4 v1 = bfloat4(u[4], u[5], u[6], u[7]) * sc_bf;
    dst4[0] = v0;
    dst4[1] = v1;
}

// Cooperative stage of one [TN=64, BK=64] OCP MXFP8 (E4M3 + UE8M0 g32) tile into
// threadgroup bfloat SRAM.
// 128 threads -> 1 thread per 32-element half-row (1 block-32, 4 coalesced ulong loads + 1 UE8M0 byte).
template <bool FullTile>
GRAIN_INLINE void grain_stage_mxfp8_64x64(
    threadgroup bfloat* dst,
    device const uchar* B_packed,
    device const uchar* B_scales,
    uint n0,
    uint k_base,
    uint tid,
    constant GrainGemmParams& p)
{
    const uint ln = tid >> 1u;      // 0..63
    const uint half_row = tid & 1u; // 0..1
    const uint gn = n0 + ln;
    const uint k_chunk = k_base + half_row * 32u;

    threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(
        dst + ln * 64u + half_row * 32u);

    if (FullTile || (gn < p.N && k_chunk + 32u <= p.K)) {
        const ulong b_off = grain_offset_2d(gn, p.B_stride, k_chunk);
        const device ulong* src8 = reinterpret_cast<device const ulong*>(B_packed + b_off);
        const ulong r0 = src8[0];
        const ulong r1 = src8[1];
        const ulong r2 = src8[2];
        const ulong r3 = src8[3];

        const ulong s_off = grain_offset_2d(gn, p.B_scale_stride, k_chunk >> 5u);
        const uchar e = B_scales[s_off];
        const bfloat sc_bf = grain_ue8m0_to_bfloat_fast(e);

        grain_unpack_mxfp8_8_bf16(r0, sc_bf, dst4 + 0);
        grain_unpack_mxfp8_8_bf16(r1, sc_bf, dst4 + 2);
        grain_unpack_mxfp8_8_bf16(r2, sc_bf, dst4 + 4);
        grain_unpack_mxfp8_8_bf16(r3, sc_bf, dst4 + 6);
    } else if (gn < p.N && k_chunk < p.K) {
        const ulong b_off = grain_offset_2d(gn, p.B_stride, k_chunk);
        const ulong s_off = grain_offset_2d(gn, p.B_scale_stride, k_chunk >> 5u);
        const float sc = grain_ue8m0_to_float(B_scales[s_off]);
        const uint rem = p.K - k_chunk;
        threadgroup bfloat* dst1 = dst + ln * 64u + half_row * 32u;
        for (uint j = 0u; j < 32u; ++j) {
            if (j < rem) {
                dst1[j] = bfloat(grain_fp8_e4m3_finite_to_float(B_packed[b_off + j]) * sc);
            } else {
                dst1[j] = bfloat(0.0f);
            }
        }
    } else {
        GRAIN_UNROLL_FULL
        for (uint j = 0u; j < 8u; ++j) {
            dst4[j] = bfloat4(bfloat(0.0f));
        }
    }
}

// TG-staged BF16 x MXFP8 (E4M3 + UE8M0 g32) -> BF16 / FP32 NAX matmul2d.
// Zero activation quantization pre-pass: keeps activations in BF16 and unpacks
// double-buffered 64x64 MXFP8 B tiles directly into threadgroup bfloat SRAM via
// hardware <metal_packed_numeric> FP8 unpack + exact bfloat UE8M0 power-of-two scaling,
// feeding Apple10 BF16 NAX matmul2d (32.63 TF ceiling, beating 20.81 TF gemm_mxfp8_a8!).
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(N, TN), div_ceil(M, TM), 1)
//   threadsPerThreadgroup = (128, 1, 1) (4 simdgroups, requiredThreadsPerThreadgroup = 128)
template <int TM, int TN, typename OutT>
[[kernel]] void gemm_mxfp8_w8a16_nax_impl(
    device bfloat* A               [[buffer(0)]],
    device const uchar* B_packed   [[buffer(1)]],
    device const uchar* B_scales   [[buffer(2)]],
    device OutT* C_ptr             [[buffer(3)]],
    constant GrainGemmParams& p    [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    static_assert(TN == 64, "gemm_mxfp8_w8a16_nax_impl expects TN == 64");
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

    auto A_t = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        A, dextents<int32_t, 2>(int(p.K), int(p.M)),
        array<int32_t, 2>{1, int(p.A_stride)});

    threadgroup bfloat tg_B0[TN * 64];
    threadgroup bfloat tg_B1[TN * 64];
    auto tgB0 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_B0, dextents<int32_t, 2>(64, TN));
    auto tgB1 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_B1, dextents<int32_t, 2>(64, TN));

    const uint full_steps = p.K / 64u;
    const bool has_k_tail = (full_steps * 64u) < p.K;
    const bool interior_mn = (m0 + uint(TM) <= p.M) && (n0 + uint(TN) <= p.N);

    if (interior_mn && full_steps >= 2u) {
        grain_stage_mxfp8_64x64<true>(tg_B0, B_packed, B_scales, n0, 0u, tid, p);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA0 = A_t.template slice<64, TM>(0, int(m0));
        auto cAcc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tgB0), float>();
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                cAcc[i] = 0.0f;
            }
        }

        uint step = 0u;
        const uint pair_end = full_steps & ~1u;
        for (; step < pair_end; step += 2u) {
            const uint k0 = step * 64u;
            const uint k1 = k0 + 64u;
            const uint k2 = k1 + 64u;

            auto sA_even = A_t.template slice<64, TM>(int(k0), int(m0));
            op.run(sA_even, tgB0, cAcc);
            grain_stage_mxfp8_64x64<true>(tg_B1, B_packed, B_scales, n0, k1, tid, p);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto sA_odd = A_t.template slice<64, TM>(int(k1), int(m0));
            op.run(sA_odd, tgB1, cAcc);
            if (step + 2u < full_steps) {
                grain_stage_mxfp8_64x64<true>(tg_B0, B_packed, B_scales, n0, k2, tid, p);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else if (has_k_tail) {
                grain_stage_mxfp8_64x64<false>(tg_B0, B_packed, B_scales, n0, k2, tid, p);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (step < full_steps) {
            const uint k_last = step * 64u;
            auto sA_last = A_t.template slice<64, TM>(int(k_last), int(m0));
            op.run(sA_last, tgB0, cAcc);
            if (has_k_tail) {
                grain_stage_mxfp8_64x64<false>(tg_B1, B_packed, B_scales, n0, k_last + 64u, tid, p);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto sA_tail = A_t.slice(int(k_last + 64u), int(m0));
                op.run(sA_tail, tgB1, cAcc);
            }
        } else if (has_k_tail) {
            auto sA_tail = A_t.slice(int(full_steps * 64u), int(m0));
            op.run(sA_tail, tgB0, cAcc);
        }

        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                const auto idx = cAcc.get_multidimensional_index(i);
                const uint gn = n0 + uint(idx[0]);
                const uint gm = m0 + uint(idx[1]);
                C_ptr[grain_offset_2d(gm, p.C_stride, gn)] = OutT(cAcc[i]);
            }
        }
    } else {
        const uint num_steps = grain_div_ceil_u32(p.K, 64u);
        grain_stage_mxfp8_64x64<false>(tg_B0, B_packed, B_scales, n0, 0u, tid, p);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA0 = A_t.slice(0, int(m0));
        auto cAcc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tgB0), float>();
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                cAcc[i] = 0.0f;
            }
        }

        for (uint step = 0u; step < num_steps; ++step) {
            const uint cur = step & 1u;
            const uint k_cur = step * 64u;
            const uint next_step = step + 1u;

            auto sA = A_t.slice(int(k_cur), int(m0));
            if (cur == 0u) {
                op.run(sA, tgB0, cAcc);
            } else {
                op.run(sA, tgB1, cAcc);
            }

            if (next_step < num_steps) {
                if (cur == 0u) {
                    grain_stage_mxfp8_64x64<false>(tg_B1, B_packed, B_scales, n0, next_step * 64u, tid, p);
                } else {
                    grain_stage_mxfp8_64x64<false>(tg_B0, B_packed, B_scales, n0, next_step * 64u, tid, p);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                const auto idx = cAcc.get_multidimensional_index(i);
                const uint gn = n0 + uint(idx[0]);
                const uint gm = m0 + uint(idx[1]);
                if (gm < p.M && gn < p.N) {
                    C_ptr[grain_offset_2d(gm, p.C_stride, gn)] = OutT(cAcc[i]);
                }
            }
        }
    }
}

template [[host_name("gemm_mxfp8_w8a16_nax_64x64_bf16")]] kernel void gemm_mxfp8_w8a16_nax_impl<64, 64, bfloat>(
    device bfloat*, device const uchar*, device const uchar*, device bfloat*,
    constant GrainGemmParams&, uint2, uint);
template [[host_name("gemm_mxfp8_w8a16_nax_128x64_bf16")]] kernel void gemm_mxfp8_w8a16_nax_impl<128, 64, bfloat>(
    device bfloat*, device const uchar*, device const uchar*, device bfloat*,
    constant GrainGemmParams&, uint2, uint);
template [[host_name("gemm_mxfp8_w8a16_nax_64x64_f32")]] kernel void gemm_mxfp8_w8a16_nax_impl<64, 64, float>(
    device bfloat*, device const uchar*, device const uchar*, device float*,
    constant GrainGemmParams&, uint2, uint);
