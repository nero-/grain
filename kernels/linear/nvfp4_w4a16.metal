#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/moe.h"

using namespace metal;
using namespace mpp::tensor_ops;

// Exact block-16 NVFP4 (E2M1 nibbles + E4M3 block-16 scales + FP32 global_scale) decode GEMV.
// NEVER converts to integer affine: decodes packed E2M1 nibbles + E4M3 scales directly via
// `grain_unpack_4o6_4` zero-LUT IEEE-754 FP16 bit-identity decode, accumulates in FP32 with
// bfloat activations (preserving full |x| = 1e5 dynamic range), and rescales once by
// `p.global_scale` in the epilogue.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(N, 4), div_ceil(M, BM), 1)
//   threadsPerThreadgroup = (128, 1, 1) (4 simdgroups, 1 output col N per simdgroup)
template <int BM>
[[kernel]] void qmv4_nvfp4_impl(
    device const bfloat* A         [[buffer(0)]],
    device const uchar* B_packed   [[buffer(1)]],
    device const uchar* B_scales   [[buffer(2)]],
    device float* C_ptr            [[buffer(3)]],
    constant GrainNvfp4Params& p   [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 4u + simd_id;
    const uint m0 = tgid.y * uint(BM);
    if (n >= p.N || m0 >= p.M) {
        return;
    }

    float4 acc4[BM];
    GRAIN_UNROLL_FULL
    for (int bm = 0; bm < BM; ++bm) {
        acc4[bm] = float4(0.0f);
    }

    const uint num_blocks32 = p.K / 32u;
    const uint b_row_bytes = p.B_stride >> 1u;
    const ulong b_row_base = grain_offset_2d(n, b_row_bytes, 0u);
    const ulong s_row_base = grain_offset_2d(n, p.B_scale_stride, 0u);

    for (uint blk = lane; blk < num_blocks32; blk += 32u) {
        const ulong w_off = b_row_base + ulong(blk) * 16ull;
        const uint4 raw = *reinterpret_cast<device const uint4*>(B_packed + w_off);

        const uchar sc0 = B_scales[s_row_base + 2u * blk];
        const uchar sc1 = B_scales[s_row_base + 2u * blk + 1u];

        const float4 w0 = grain_unpack_4o6_4(ushort(raw.x), sc0);
        const float4 w1 = grain_unpack_4o6_4(ushort(raw.x >> 16u), sc0);
        const float4 w2 = grain_unpack_4o6_4(ushort(raw.y), sc0);
        const float4 w3 = grain_unpack_4o6_4(ushort(raw.y >> 16u), sc0);
        const float4 w4 = grain_unpack_4o6_4(ushort(raw.z), sc1);
        const float4 w5 = grain_unpack_4o6_4(ushort(raw.z >> 16u), sc1);
        const float4 w6 = grain_unpack_4o6_4(ushort(raw.w), sc1);
        const float4 w7 = grain_unpack_4o6_4(ushort(raw.w >> 16u), sc1);

        const uint k_base = blk * 32u;
        if constexpr (BM == 1) {
            const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(
                A + grain_offset_2d(m0, p.A_stride, k_base));
            acc4[0] = fma(float4(x4[0]), w0, acc4[0]);
            acc4[0] = fma(float4(x4[1]), w1, acc4[0]);
            acc4[0] = fma(float4(x4[2]), w2, acc4[0]);
            acc4[0] = fma(float4(x4[3]), w3, acc4[0]);
            acc4[0] = fma(float4(x4[4]), w4, acc4[0]);
            acc4[0] = fma(float4(x4[5]), w5, acc4[0]);
            acc4[0] = fma(float4(x4[6]), w6, acc4[0]);
            acc4[0] = fma(float4(x4[7]), w7, acc4[0]);
        } else {
            GRAIN_UNROLL_FULL
            for (int bm = 0; bm < BM; ++bm) {
                const uint gm = m0 + uint(bm);
                if (gm < p.M) {
                    const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(
                        A + grain_offset_2d(gm, p.A_stride, k_base));
                    acc4[bm] = fma(float4(x4[0]), w0, acc4[bm]);
                    acc4[bm] = fma(float4(x4[1]), w1, acc4[bm]);
                    acc4[bm] = fma(float4(x4[2]), w2, acc4[bm]);
                    acc4[bm] = fma(float4(x4[3]), w3, acc4[bm]);
                    acc4[bm] = fma(float4(x4[4]), w4, acc4[bm]);
                    acc4[bm] = fma(float4(x4[5]), w5, acc4[bm]);
                    acc4[bm] = fma(float4(x4[6]), w6, acc4[bm]);
                    acc4[bm] = fma(float4(x4[7]), w7, acc4[bm]);
                }
            }
        }
    }

    GRAIN_UNROLL_FULL
    for (int bm = 0; bm < BM; ++bm) {
        const float lane_sum = (acc4[bm].x + acc4[bm].y) + (acc4[bm].z + acc4[bm].w);
        const float total = simd_sum(lane_sum) * p.global_scale;
        const uint gm = m0 + uint(bm);
        if (lane == 0u && gm < p.M) {
            C_ptr[grain_offset_2d(gm, p.C_stride, n)] = total;
        }
    }
}

// Cooperative stage of one [TN=64, BK=64] block-16 NVFP4 tile into threadgroup bfloat.
// 128 threads -> 1 thread per 32-element half-row (2 block-16s, 1 coalesced uint4 load + 2 E4M3 scales).
template <bool FullTile>
GRAIN_INLINE void grain_stage_nvfp4_64x64(
    threadgroup bfloat* dst,
    device const uchar* B_packed,
    device const uchar* B_scales,
    uint n0,
    uint k_base,
    uint tid,
    uint b_row_bytes,
    constant GrainNvfp4Params& p)
{
    const uint ln = tid >> 1u;      // 0..63
    const uint half_row = tid & 1u; // 0..1
    const uint gn = n0 + ln;
    const uint k_chunk = k_base + half_row * 32u;

    threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(
        dst + ln * 64u + half_row * 32u);

    if (FullTile || (gn < p.N && k_chunk < p.K)) {
        const ulong b_off = grain_offset_2d(gn, b_row_bytes, k_chunk >> 1u);
        const uint4 raw = *reinterpret_cast<device const uint4*>(B_packed + b_off);
        const ulong s_off = grain_offset_2d(gn, p.B_scale_stride, k_chunk >> 4u);
        const uchar sc0 = B_scales[s_off];
        const uchar sc1 = B_scales[s_off + 1ull];

        dst4[0] = bfloat4(grain_unpack_4o6_4(ushort(raw.x), sc0));
        dst4[1] = bfloat4(grain_unpack_4o6_4(ushort(raw.x >> 16u), sc0));
        dst4[2] = bfloat4(grain_unpack_4o6_4(ushort(raw.y), sc0));
        dst4[3] = bfloat4(grain_unpack_4o6_4(ushort(raw.y >> 16u), sc0));
        dst4[4] = bfloat4(grain_unpack_4o6_4(ushort(raw.z), sc1));
        dst4[5] = bfloat4(grain_unpack_4o6_4(ushort(raw.z >> 16u), sc1));
        dst4[6] = bfloat4(grain_unpack_4o6_4(ushort(raw.w), sc1));
        dst4[7] = bfloat4(grain_unpack_4o6_4(ushort(raw.w >> 16u), sc1));
    } else {
        GRAIN_UNROLL_FULL
        for (uint j = 0u; j < 8u; ++j) {
            dst4[j] = bfloat4(bfloat(0.0f));
        }
    }
}

// Block-16 NVFP4 W4A16 prefill GEMM: unpacks E2M1 * E4M3 into double-buffered threadgroup bfloat
// tiles (1 barrier per K-step) feeding unbroken long-K `bfloat x bfloat -> float` NAX matmul2d,
// multiplied by `p.global_scale` in the FP32 epilogue.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(N, TN), div_ceil(M, TM), 1)
//   threadsPerThreadgroup = (128, 1, 1) (4 simdgroups, requiredThreadsPerThreadgroup = 128)
template <int TM, int TN>
[[kernel]] void gemm_nvfp4_w4a16_impl(
    device bfloat* A               [[buffer(0)]],
    device const uchar* B_packed   [[buffer(1)]],
    device const uchar* B_scales   [[buffer(2)]],
    device float* C_ptr            [[buffer(3)]],
    constant GrainNvfp4Params& p   [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    static_assert(TN == 64, "gemm_nvfp4_w4a16_impl expects TN == 64");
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

    const uint b_row_bytes = p.B_stride >> 1u;
    const uint full_steps = p.K / 64u;
    const bool has_k_tail = (full_steps * 64u) < p.K;
    const bool interior_mn = (m0 + uint(TM) <= p.M) && (n0 + uint(TN) <= p.N);

    if (interior_mn && full_steps >= 2u) {
        grain_stage_nvfp4_64x64<true>(tg_B0, B_packed, B_scales, n0, 0u, tid, b_row_bytes, p);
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
            grain_stage_nvfp4_64x64<true>(tg_B1, B_packed, B_scales, n0, k1, tid, b_row_bytes, p);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto sA_odd = A_t.template slice<64, TM>(int(k1), int(m0));
            op.run(sA_odd, tgB1, cAcc);
            if (step + 2u < full_steps) {
                grain_stage_nvfp4_64x64<true>(tg_B0, B_packed, B_scales, n0, k2, tid, b_row_bytes, p);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else if (has_k_tail) {
                grain_stage_nvfp4_64x64<false>(tg_B0, B_packed, B_scales, n0, k2, tid, b_row_bytes, p);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (step < full_steps) {
            const uint k_last = step * 64u;
            auto sA_last = A_t.template slice<64, TM>(int(k_last), int(m0));
            op.run(sA_last, tgB0, cAcc);
            if (has_k_tail) {
                grain_stage_nvfp4_64x64<false>(tg_B1, B_packed, B_scales, n0, k_last + 64u, tid, b_row_bytes, p);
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
                auto idx = cAcc.get_multidimensional_index(i);
                const uint gn = n0 + uint(idx[0]);
                const uint gm = m0 + uint(idx[1]);
                C_ptr[grain_offset_2d(gm, p.C_stride, gn)] = cAcc[i] * p.global_scale;
            }
        }
    } else {
        const uint num_steps = grain_div_ceil_u32(p.K, 64u);
        grain_stage_nvfp4_64x64<false>(tg_B0, B_packed, B_scales, n0, 0u, tid, b_row_bytes, p);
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
                    grain_stage_nvfp4_64x64<false>(tg_B1, B_packed, B_scales, n0, next_step * 64u, tid, b_row_bytes, p);
                } else {
                    grain_stage_nvfp4_64x64<false>(tg_B0, B_packed, B_scales, n0, next_step * 64u, tid, b_row_bytes, p);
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
                    C_ptr[grain_offset_2d(gm, p.C_stride, gn)] = cAcc[i] * p.global_scale;
                }
            }
        }
    }
}

template [[host_name("qmv4_nvfp4_bm1")]] kernel void qmv4_nvfp4_impl<1>(
    device const bfloat*, device const uchar*, device const uchar*, device float*,
    constant GrainNvfp4Params&, uint2, uint, uint);
template [[host_name("qmv4_nvfp4_bm2")]] kernel void qmv4_nvfp4_impl<2>(
    device const bfloat*, device const uchar*, device const uchar*, device float*,
    constant GrainNvfp4Params&, uint2, uint, uint);
template [[host_name("qmv4_nvfp4_bm4")]] kernel void qmv4_nvfp4_impl<4>(
    device const bfloat*, device const uchar*, device const uchar*, device float*,
    constant GrainNvfp4Params&, uint2, uint, uint);

template [[host_name("gemm_nvfp4_w4a16_64x64")]] kernel void gemm_nvfp4_w4a16_impl<64, 64>(
    device bfloat*, device const uchar*, device const uchar*, device float*,
    constant GrainNvfp4Params&, uint2, uint);
template [[host_name("gemm_nvfp4_w4a16_128x64")]] kernel void gemm_nvfp4_w4a16_impl<128, 64>(
    device bfloat*, device const uchar*, device const uchar*, device float*,
    constant GrainNvfp4Params&, uint2, uint);
