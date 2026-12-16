#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/linear.h"

using namespace metal;

// Decode GEMV / thin-M GEMM for per-channel symmetric INT8 weights (NT [N, B_stride]).
// Reads bfloat activations directly (zero pre-pass), performs coalesced 16-byte int4 loads
// (16 int8_t weights per lane = 512B/iteration per simdgroup), accumulates in FP32 float4,
// and multiplies once by B_scale[n] after simd_sum.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(N, 4), div_ceil(M, BM), 1)
//   threadsPerThreadgroup = (128, 1, 1) (4 simdgroups, 1 output row N per simdgroup)
template <int BM>
[[kernel]] void qmv8_int8_impl(
    device const bfloat* A_ptr     [[buffer(0)]],
    device const int8_t* B_q       [[buffer(1)]],
    device const float* B_scale    [[buffer(2)]],
    device float* C_ptr            [[buffer(3)]],
    constant GrainQmvParams& p     [[buffer(4)]],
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

    const uint num_blocks = p.K / 16u;
    const ulong b_row_base = grain_offset_2d(n, p.B_stride, 0u);

    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        const ulong w_off = b_row_base + ulong(blk) * 16ull;
        const int4 raw = *reinterpret_cast<device const int4*>(B_q + w_off);
        const float4 w0 = float4(as_type<char4>(raw.x));
        const float4 w1 = float4(as_type<char4>(raw.y));
        const float4 w2 = float4(as_type<char4>(raw.z));
        const float4 w3 = float4(as_type<char4>(raw.w));

        const uint k_base = blk * 16u;
        if constexpr (BM == 1) {
            const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(
                A_ptr + grain_offset_2d(m0, p.A_stride, k_base));
            acc4[0] = fma(float4(x4[0]), w0, acc4[0]);
            acc4[0] = fma(float4(x4[1]), w1, acc4[0]);
            acc4[0] = fma(float4(x4[2]), w2, acc4[0]);
            acc4[0] = fma(float4(x4[3]), w3, acc4[0]);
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
                }
            }
        }
    }

    // Scalar tail if K is not a multiple of 16
    const uint k_tail = num_blocks * 16u + lane;
    if (k_tail < p.K) {
        const float w = float(B_q[b_row_base + k_tail]);
        GRAIN_UNROLL_FULL
        for (int bm = 0; bm < BM; ++bm) {
            const uint gm = m0 + uint(bm);
            if (gm < p.M) {
                acc4[bm].x = fma(float(A_ptr[grain_offset_2d(gm, p.A_stride, k_tail)]), w, acc4[bm].x);
            }
        }
    }

    const float w_scale = B_scale[n];
    GRAIN_UNROLL_FULL
    for (int bm = 0; bm < BM; ++bm) {
        const float lane_sum = (acc4[bm].x + acc4[bm].y) + (acc4[bm].z + acc4[bm].w);
        const float total = simd_sum(lane_sum) * w_scale;
        const uint gm = m0 + uint(bm);
        if (lane == 0u && gm < p.M) {
            C_ptr[grain_offset_2d(gm, p.C_stride, n)] = total;
        }
    }
}

template [[host_name("qmv8_int8_bm1")]] kernel void qmv8_int8_impl<1>(
    device const bfloat*, device const int8_t*, device const float*,
    device float*, constant GrainQmvParams&, uint2, uint, uint);
template [[host_name("qmv8_int8_bm2")]] kernel void qmv8_int8_impl<2>(
    device const bfloat*, device const int8_t*, device const float*,
    device float*, constant GrainQmvParams&, uint2, uint, uint);
template [[host_name("qmv8_int8_bm4")]] kernel void qmv8_int8_impl<4>(
    device const bfloat*, device const int8_t*, device const float*,
    device float*, constant GrainQmvParams&, uint2, uint, uint);
template [[host_name("qmv8_int8_bm8")]] kernel void qmv8_int8_impl<8>(
    device const bfloat*, device const int8_t*, device const float*,
    device float*, constant GrainQmvParams&, uint2, uint, uint);
