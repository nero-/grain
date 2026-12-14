#include <metal_stdlib>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/linear.h"

using namespace metal;

// Decode GEMV / thin-M GEMM for signed INT4 g64 affine (QA8 weights: q_s = q ^ 0x8, B' = B + 8*S).
// Reads bfloat activations directly (zero pre-pass), unpacks int4b_format weights via
// hardware metal::unpack<half>, and reuses each weight load across BM rows of X.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(N, 4), div_ceil(M, BM), 1)
//   threadsPerThreadgroup = (128, 1, 1) (4 simdgroups, 1 output col N per simdgroup)
template <int BM>
[[kernel]] void qmv4_qa8_impl(
    device const bfloat* A_ptr     [[buffer(0)]],
    device const uchar* B_data     [[buffer(1)]],
    device const half* W_scales    [[buffer(2)]],
    device const half* W_biases    [[buffer(3)]],
    device float* C_ptr            [[buffer(4)]],
    constant GrainQmvParams& p     [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 4u + simd_id;
    const uint m0 = tgid.y * uint(BM);
    if (n >= p.N || m0 >= p.M) {
        return;
    }

    float acc[BM];
    GRAIN_UNROLL_FULL
    for (int bm = 0; bm < BM; ++bm) {
        acc[bm] = 0.0f;
    }

    // Each lane processes 32 elements per iteration (half a 64-element group: g = blk >> 1).
    const uint num_blocks = p.K / 32u;
    const uint b_row_bytes = p.B_stride / 2u;
    const ulong b_row_base = grain_offset_2d(n, b_row_bytes, 0u);
    const ulong s_row_base = grain_offset_2d(n, p.B_scale_stride, 0u);

    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        const ulong w_off = b_row_base + ulong(blk) * 16ull;
        const ulong2 raw = *reinterpret_cast<device const ulong2*>(B_data + w_off);

        const vec<half, 16> q0 = grain_unpack_int4_16<half>(as_type<packed_vec<uchar, 8>>(raw.x));
        const vec<half, 16> q1 = grain_unpack_int4_16<half>(as_type<packed_vec<uchar, 8>>(raw.y));

        const uint g = blk >> 1u;
        const float ws = float(W_scales[s_row_base + g]);
        const float wb = float(W_biases[s_row_base + g]);

        const uint k_base = blk * 32u;
        GRAIN_UNROLL_FULL
        for (int bm = 0; bm < BM; ++bm) {
            const uint gm = m0 + uint(bm);
            if (gm < p.M) {
                const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(
                    A_ptr + grain_offset_2d(gm, p.A_stride, k_base));
                float d = 0.0f;
                float x_sum = 0.0f;
                GRAIN_UNROLL_FULL
                for (uint j = 0; j < 4u; ++j) {
                    const float4 xv = float4(x4[j]);
                    const uint o = j * 4u;
                    d = fma(xv.x, float(q0[o]), d);
                    d = fma(xv.y, float(q0[o + 1u]), d);
                    d = fma(xv.z, float(q0[o + 2u]), d);
                    d = fma(xv.w, float(q0[o + 3u]), d);
                    x_sum += (xv.x + xv.y) + (xv.z + xv.w);
                }
                GRAIN_UNROLL_FULL
                for (uint j = 0; j < 4u; ++j) {
                    const float4 xv = float4(x4[4u + j]);
                    const uint o = j * 4u;
                    d = fma(xv.x, float(q1[o]), d);
                    d = fma(xv.y, float(q1[o + 1u]), d);
                    d = fma(xv.z, float(q1[o + 2u]), d);
                    d = fma(xv.w, float(q1[o + 3u]), d);
                    x_sum += (xv.x + xv.y) + (xv.z + xv.w);
                }
                acc[bm] = fma(d, ws, fma(x_sum, wb, acc[bm]));
            }
        }
    }

    GRAIN_UNROLL_FULL
    for (int bm = 0; bm < BM; ++bm) {
        const float total = simd_sum(acc[bm]);
        const uint gm = m0 + uint(bm);
        if (lane == 0u && gm < p.M) {
            C_ptr[grain_offset_2d(gm, p.C_stride, n)] = total;
        }
    }
}

template [[host_name("qmv4_qa8_bm1")]] kernel void qmv4_qa8_impl<1>(
    device const bfloat*, device const uchar*, device const half*, device const half*,
    device float*, constant GrainQmvParams&, uint2, uint, uint);
template [[host_name("qmv4_qa8_bm2")]] kernel void qmv4_qa8_impl<2>(
    device const bfloat*, device const uchar*, device const half*, device const half*,
    device float*, constant GrainQmvParams&, uint2, uint, uint);
template [[host_name("qmv4_qa8_bm4")]] kernel void qmv4_qa8_impl<4>(
    device const bfloat*, device const uchar*, device const half*, device const half*,
    device float*, constant GrainQmvParams&, uint2, uint, uint);
template [[host_name("qmv4_qa8_bm8")]] kernel void qmv4_qa8_impl<8>(
    device const bfloat*, device const uchar*, device const half*, device const half*,
    device float*, constant GrainQmvParams&, uint2, uint, uint);
