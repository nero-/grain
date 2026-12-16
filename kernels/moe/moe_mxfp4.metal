#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/moe.h"

using namespace metal;
using namespace mpp::tensor_ops;

// GPU-indexed OCP MXFP4 (E2M1 + UE8M0 block-32) MoE decode GEMV over [E, N, B_stride/2] weights.
// Operates on `total_rows = p.M * p.top_k` (token, expert) pairs via `expert_ids[r]` and
// `a_row_map[r]` (so ONE kernel serves both FC1 with `a_row_map[r] = r / top_k` and FC2 with
// `a_row_map[r] = r`). Uses zero-LUT IEEE-754 FP16 bit-identity decode (`grain_fp4_4_scaled_f32`),
// matching `qmv4_mxfp4_bm1` bandwidth efficiency (>= 240 GB/s on K=2880 -> S_elems=3072,
// scale_stride=96 B).
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(N, 4), M * top_k, 1)
//   threadsPerThreadgroup = (128, 1, 1) (4 simdgroups, 1 output col N per simdgroup)
[[kernel]] void moe_mxfp4_decode_bm1(
    device const bfloat* A            [[buffer(0)]],
    device const uchar* W_packed      [[buffer(1)]],
    device const uchar* W_scales      [[buffer(2)]],
    device const bfloat* W_bias       [[buffer(3)]],
    device const int* expert_ids      [[buffer(4)]],
    device const int* a_row_map       [[buffer(5)]],
    device float* C_out               [[buffer(6)]],
    constant GrainMoeGemmParams& p    [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 4u + simd_id;
    const uint r = tgid.y;
    const uint total_rows = p.M * p.top_k;
    if (n >= p.N || r >= total_rows) {
        return;
    }

    const int e_i = simd_broadcast_first(expert_ids[r]);
    const int a_row_i = simd_broadcast_first(a_row_map[r]);
    if (e_i < 0 || uint(e_i) >= p.num_experts || a_row_i < 0) {
        if (lane == 0u) {
            C_out[grain_offset_2d(r, p.C_stride, n)] = 0.0f;
        }
        return;
    }

    const uint e = uint(e_i);
    const uint a_row = uint(a_row_i);
    const uint num_blocks = p.K / 32u;
    const uint b_row_bytes = p.B_stride >> 1u;
    const ulong expert_row = ulong(e) * ulong(p.N) + ulong(n);
    const device uchar* W_row = W_packed + expert_row * ulong(b_row_bytes);
    const device uchar* S_row = W_scales + expert_row * ulong(p.B_scale_stride);
    const device bfloat* A_row = A + ulong(a_row) * ulong(p.A_stride);

    float acc = 0.0f;
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        const uint4 raw = *reinterpret_cast<device const uint4*>(W_row + blk * 16u);

        const uchar e_sc = S_row[blk];
        const float w_scale = select(as_type<float>(uint(e_sc) << 23u),
                                     as_type<float>(0x00400000u),
                                     e_sc == 0u);

        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(A_row + blk * 32u);

        float4 d4 = float4(x4[0]) * grain_fp4_4_scaled_f32(raw.x);
        d4 = fma(float4(x4[1]), grain_fp4_4_scaled_f32(raw.x >> 16u), d4);
        d4 = fma(float4(x4[2]), grain_fp4_4_scaled_f32(raw.y), d4);
        d4 = fma(float4(x4[3]), grain_fp4_4_scaled_f32(raw.y >> 16u), d4);
        d4 = fma(float4(x4[4]), grain_fp4_4_scaled_f32(raw.z), d4);
        d4 = fma(float4(x4[5]), grain_fp4_4_scaled_f32(raw.z >> 16u), d4);
        d4 = fma(float4(x4[6]), grain_fp4_4_scaled_f32(raw.w), d4);
        d4 = fma(float4(x4[7]), grain_fp4_4_scaled_f32(raw.w >> 16u), d4);

        const float d = ((d4.x + d4.y) + (d4.z + d4.w)) * 16384.0f;
        acc = fma(d, w_scale, acc);
    }

    float total = simd_sum(acc);
    if (lane == 0u) {
        if (p.has_bias != 0u) {
            total += float(W_bias[expert_row]);
        }
        C_out[grain_offset_2d(r, p.C_stride, n)] = total;
    }
}

// Per-expert grouped TG-staged NAX prefill kernel for OCP MXFP4 MoE (`bfloat x bfloat -> float`
// matmul2d over unpacked threadgroup bfloat tiles, preserving full BF16 outlier dynamic range).
// Each threadgroup owns one (n_tile = 64 cols, expert e) slice, deterministically collects
// routed pairs in chunks of up to 64 rows, runs unbroken long-K NAX matmul2d across K,
// and scatters FP32 results (plus optional BF16 expert bias) directly to `C_out[r, n]`.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(N, 64), num_experts, 1)
//   threadsPerThreadgroup = (128, 1, 1) (4 simdgroups, requiredThreadsPerThreadgroup = 128)
[[kernel]] void moe_mxfp4_prefill(
    device const bfloat* A            [[buffer(0)]],
    device const uchar* W_packed      [[buffer(1)]],
    device const uchar* W_scales      [[buffer(2)]],
    device const bfloat* W_bias       [[buffer(3)]],
    device const int* expert_ids      [[buffer(4)]],
    device const int* a_row_map       [[buffer(5)]],
    device float* C_out               [[buffer(6)]],
    constant GrainMoeGemmParams& p    [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    const uint n0 = tgid.x * 64u;
    const uint e = tgid.y;
    const uint total_rows = p.M * p.top_k;
    if (n0 >= p.N || e >= p.num_experts) {
        return;
    }

    // Expert 0 cleanly zeroes any skipped/invalid rows in this N-tile so poisoned buffers stay NaN-free.
    if (e == 0u) {
        for (uint r = 0u; r < total_rows; ++r) {
            const int eid = expert_ids[r];
            const int ar = a_row_map[r];
            if (eid < 0 || uint(eid) >= p.num_experts || ar < 0) {
                if (tid < 64u && (n0 + tid) < p.N) {
                    C_out[grain_offset_2d(r, p.C_stride, n0 + tid)] = 0.0f;
                }
            }
        }
    }

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat tg_A[64 * 64];
    threadgroup bfloat tg_B[64 * 64];
    threadgroup uint   tg_rows[64];
    threadgroup uint   tg_arows[64];
    threadgroup uint   tg_sg_tot[2];

    auto tgA_tensor = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_A, dextents<int32_t, 2>(64, 64));
    auto tgB_tensor = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_B, dextents<int32_t, 2>(64, 64));

    const uint b_row_bytes = p.B_stride >> 1u;
    const ulong expert_base_row = ulong(e) * ulong(p.N);
    const uint num_k_steps = grain_div_ceil_u32(p.K, 64u);

    uint scan_pos = 0u;
    while (scan_pos < total_rows) {
        // Deterministically gather up to 64 routed rows targeting expert `e`.
        uint batch_m = 0u;
        while (scan_pos < total_rows && batch_m < 64u) {
            const uint step_len = min(64u - batch_m, total_rows - scan_pos);
            bool match = false;
            int ar = -1;
            if (tid < step_len) {
                const uint r = scan_pos + tid;
                const int eid = expert_ids[r];
                ar = a_row_map[r];
                match = (eid == int(e)) && (ar >= 0);
            }
            const uint flag = match ? 1u : 0u;
            const uint sg_off = simd_prefix_exclusive_sum(flag);
            const uint sg_tot = simd_sum(flag);
            if (lane == 0u && simd_id < 2u) {
                tg_sg_tot[simd_id] = sg_tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint tot0 = tg_sg_tot[0];
            const uint tot1 = tg_sg_tot[1];
            if (flag != 0u) {
                const uint dst = batch_m + ((simd_id == 0u) ? 0u : tot0) + sg_off;
                tg_rows[dst] = scan_pos + tid;
                tg_arows[dst] = uint(ar);
            }
            batch_m += tot0 + tot1;
            scan_pos += step_len;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (batch_m == 0u) {
            break;
        }

        auto cAcc = op.template get_destination_cooperative_tensor<decltype(tgA_tensor), decltype(tgB_tensor), float>();
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                cAcc[i] = 0.0f;
            }
        }

        const uint ln = tid >> 1u;       // 0..63
        const uint half_row = tid & 1u;  // 0..1 (each thread handles 32 contiguous K elems)
        const uint gn = n0 + ln;
        const ulong expert_row = expert_base_row + ulong(gn);
        const ulong b_row_base = expert_row * ulong(b_row_bytes);
        const ulong s_row_base = expert_row * ulong(p.B_scale_stride);

        for (uint step = 0u; step < num_k_steps; ++step) {
            const uint k_chunk = step * 64u + half_row * 32u;

            // Stage tg_A[ln, half_row*32 .. +32)
            threadgroup bfloat4* dstA4 = reinterpret_cast<threadgroup bfloat4*>(
                tg_A + ln * 64u + half_row * 32u);
            if (ln < batch_m && k_chunk < p.K) {
                const uint ar = tg_arows[ln];
                const device bfloat4* srcA4 = reinterpret_cast<device const bfloat4*>(
                    A + grain_offset_2d(ar, p.A_stride, k_chunk));
                GRAIN_UNROLL_FULL
                for (uint j = 0u; j < 8u; ++j) {
                    dstA4[j] = srcA4[j];
                }
            } else {
                GRAIN_UNROLL_FULL
                for (uint j = 0u; j < 8u; ++j) {
                    dstA4[j] = bfloat4(bfloat(0.0f));
                }
            }

            // Stage tg_B[ln, half_row*32 .. +32) unpacked from MXFP4 via zero-LUT FP16 bit-identity
            threadgroup bfloat4* dstB4 = reinterpret_cast<threadgroup bfloat4*>(
                tg_B + ln * 64u + half_row * 32u);
            if (gn < p.N && k_chunk < p.K) {
                const uint blk = k_chunk >> 5u;
                const uint4 raw = *reinterpret_cast<device const uint4*>(
                    W_packed + b_row_base + ulong(blk) * 16ull);
                const uchar e_sc = W_scales[s_row_base + blk];
                const float w_scale = select(as_type<float>(uint(e_sc) << 23u),
                                             as_type<float>(0x00400000u),
                                             e_sc == 0u) * 16384.0f;
                dstB4[0] = bfloat4(grain_fp4_4_scaled_f32(raw.x) * w_scale);
                dstB4[1] = bfloat4(grain_fp4_4_scaled_f32(raw.x >> 16u) * w_scale);
                dstB4[2] = bfloat4(grain_fp4_4_scaled_f32(raw.y) * w_scale);
                dstB4[3] = bfloat4(grain_fp4_4_scaled_f32(raw.y >> 16u) * w_scale);
                dstB4[4] = bfloat4(grain_fp4_4_scaled_f32(raw.z) * w_scale);
                dstB4[5] = bfloat4(grain_fp4_4_scaled_f32(raw.z >> 16u) * w_scale);
                dstB4[6] = bfloat4(grain_fp4_4_scaled_f32(raw.w) * w_scale);
                dstB4[7] = bfloat4(grain_fp4_4_scaled_f32(raw.w >> 16u) * w_scale);
            } else {
                GRAIN_UNROLL_FULL
                for (uint j = 0u; j < 8u; ++j) {
                    dstB4[j] = bfloat4(bfloat(0.0f));
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tgA_tensor, tgB_tensor, cAcc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Epilogue: scatter directly to C_out[tg_rows[lm], gn] (+ optional BF16 expert bias)
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                auto idx = cAcc.get_multidimensional_index(i);
                const uint col = uint(idx[0]);
                const uint row_l = uint(idx[1]);
                const uint out_n = n0 + col;
                if (row_l < batch_m && out_n < p.N) {
                    float val = cAcc[i];
                    if (p.has_bias != 0u) {
                        val += float(W_bias[expert_base_row + ulong(out_n)]);
                    }
                    C_out[grain_offset_2d(tg_rows[row_l], p.C_stride, out_n)] = val;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
