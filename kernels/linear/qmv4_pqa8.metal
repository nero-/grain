#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/linear.h"

using namespace metal;

// Unpack 4 packed UINT4 bytes (8 nibbles) via exact modular Z/256Z PQA8 arithmetic into two float4s.
GRAIN_INLINE void grain_pqa8_u32_to_f32x2(
    uint raw,
    uchar4 s2_v,
    uchar4 zs_v,
    thread float4& w0,
    thread float4& w1)
{
    const uchar4 ub = as_type<uchar4>(raw);
    const char4 lo = as_type<char4>((ub & uchar4(0x0Fu)) * s2_v - zs_v);
    const char4 hi = as_type<char4>((ub >> uchar4(4u)) * s2_v - zs_v);
    w0 = float4(char4(lo.x, hi.x, lo.y, hi.y));
    w1 = float4(char4(lo.z, hi.z, lo.w, hi.w));
}

// Decode GEMV / thin-M GEMM for PQA8 two-level progressive UINT4 weights (g=64 or g=128).
// Reads bfloat activations directly (zero pre-pass), unpacks coalesced 16-byte uint4 weight
// loads (32 nibbles) via exact integer progressive math w_i8 = (q_u4 - z2) * s2 in [-119, 119],
// accumulates in FP32 float4 across the entire K dimension, and multiplies once by B_s1[n].
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(N, 4), div_ceil(M, BM), 1)
//   threadsPerThreadgroup = (128, 1, 1) (4 simdgroups, 1 output row N per simdgroup)
template <int BM>
[[kernel]] void qmv4_pqa8_impl(
    device const bfloat* A_ptr     [[buffer(0)]],
    device const uchar* B_q        [[buffer(1)]],
    device const float* B_s1       [[buffer(2)]],
    device const uchar* B_s2       [[buffer(3)]],
    device const uchar* B_z2       [[buffer(4)]],
    device float* C_ptr            [[buffer(5)]],
    constant GrainPqa8Params& p    [[buffer(6)]],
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

    const uint num_blocks = p.K / 32u;
    const uint b_row_bytes = p.B_stride >> 1u;
    const uint group_shift = (p.group_size == 128u) ? 2u : 1u; // blk is 32 elems -> /2 (g64) or /4 (g128)
    const ulong b_row_base = grain_offset_2d(n, b_row_bytes, 0u);
    const ulong g_row_base = grain_offset_2d(n, p.num_groups, 0u);

    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        const ulong w_off = b_row_base + ulong(blk) * 16ull;
        const uint4 raw = *reinterpret_cast<device const uint4*>(B_q + w_off);

        const uint g = blk >> group_shift;
        const uchar s2 = B_s2[g_row_base + g];
        const uchar z2 = B_z2[g_row_base + g];
        const uchar4 s2_v = uchar4(s2);
        const uchar4 zs_v = uchar4(uchar(z2 * s2));

        float4 w0, w1, w2, w3, w4, w5, w6, w7;
        grain_pqa8_u32_to_f32x2(raw.x, s2_v, zs_v, w0, w1);
        grain_pqa8_u32_to_f32x2(raw.y, s2_v, zs_v, w2, w3);
        grain_pqa8_u32_to_f32x2(raw.z, s2_v, zs_v, w4, w5);
        grain_pqa8_u32_to_f32x2(raw.w, s2_v, zs_v, w6, w7);

        const uint k_base = blk * 32u;
        if constexpr (BM == 1) {
            const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(
                A_ptr + grain_offset_2d(m0, p.A_stride, k_base));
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
                        A_ptr + grain_offset_2d(gm, p.A_stride, k_base));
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

    const float s1 = B_s1[n];
    GRAIN_UNROLL_FULL
    for (int bm = 0; bm < BM; ++bm) {
        const float lane_sum = (acc4[bm].x + acc4[bm].y) + (acc4[bm].z + acc4[bm].w);
        const float total = simd_sum(lane_sum) * s1;
        const uint gm = m0 + uint(bm);
        if (lane == 0u && gm < p.M) {
            C_ptr[grain_offset_2d(gm, p.C_stride, n)] = total;
        }
    }
}

template [[host_name("qmv4_pqa8_bm1")]] kernel void qmv4_pqa8_impl<1>(
    device const bfloat*, device const uchar*, device const float*, device const uchar*,
    device const uchar*, device float*, constant GrainPqa8Params&, uint2, uint, uint);
template [[host_name("qmv4_pqa8_bm2")]] kernel void qmv4_pqa8_impl<2>(
    device const bfloat*, device const uchar*, device const float*, device const uchar*,
    device const uchar*, device float*, constant GrainPqa8Params&, uint2, uint, uint);
template [[host_name("qmv4_pqa8_bm4")]] kernel void qmv4_pqa8_impl<4>(
    device const bfloat*, device const uchar*, device const float*, device const uchar*,
    device const uchar*, device float*, constant GrainPqa8Params&, uint2, uint, uint);
template [[host_name("qmv4_pqa8_bm8")]] kernel void qmv4_pqa8_impl<8>(
    device const bfloat*, device const uchar*, device const float*, device const uchar*,
    device const uchar*, device float*, constant GrainPqa8Params&, uint2, uint, uint);
