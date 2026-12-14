#include <metal_stdlib>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/linear.h"

using namespace metal;

// Exact zero-LUT, zero-branch, zero-bank-conflict FP4 E2M1 -> half2 bit-identity:
// For EVERY nibble `nib = (s << 3) | mag` (mag in 0..7, including 0.0 and subnormal 0.5!):
//   as_type<half>(ushort(((nib & 7u) << 9u) | ((nib & 8u) << 12u))) == fp4_e2m1(nib) * 2^-14
// Decodes 2 FP4 nibbles (1 byte) into half2 in 4 bitwise ALU ops; caller rescales once per
// 32-element block by 16384.0f (= 2^14). Zero threadgroup memory, zero barriers, zero LUT stalls!
GRAIN_INLINE float4 grain_fp4_u16_scaled_f32(uint packed4) {
    const uint h01 = ((packed4 & 0x0007u) << 9u)  | ((packed4 & 0x0008u) << 12u)
                   | ((packed4 & 0x0070u) << 21u) | ((packed4 & 0x0080u) << 24u);
    const uint h23 = ((packed4 & 0x0700u) << 1u)  | ((packed4 & 0x0800u) << 4u)
                   | ((packed4 & 0x7000u) << 13u) | ((packed4 & 0x8000u) << 16u);
    const half2 v01 = as_type<half2>(h01);
    const half2 v23 = as_type<half2>(h23);
    return float4(float(v01.x), float(v01.y), float(v23.x), float(v23.y));
}

// Decode GEMV / thin-M GEMM for OCP MXFP4 (E2M1 + UE8M0 block-32).
// Reads bfloat activations directly (zero pre-pass), decodes packed FP4 E2M1 nibbles
// via exact IEEE-754 FP16 bit-identity (`2^-14 * fp4_e2m1`), and reuses coalesced
// 16-byte weight loads across BM rows of X with zero threadgroup barriers or bank conflicts.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(N, 4), div_ceil(M, BM), 1)
//   threadsPerThreadgroup = (128, 1, 1) (4 simdgroups, 1 output col N per simdgroup)
template <int BM>
[[kernel]] void qmv4_mxfp4_impl(
    device const bfloat* A_ptr     [[buffer(0)]],
    device const uchar* B_data     [[buffer(1)]],
    device const uchar* B_scales   [[buffer(2)]],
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

    float acc[BM];
    GRAIN_UNROLL_FULL
    for (int bm = 0; bm < BM; ++bm) {
        acc[bm] = 0.0f;
    }

    const uint num_blocks = p.K / 32u;
    const uint b_row_bytes = p.B_stride / 2u;
    const ulong b_row_base = grain_offset_2d(n, b_row_bytes, 0u);
    const ulong s_row_base = grain_offset_2d(n, p.B_scale_stride, 0u);

    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        const ulong w_off = b_row_base + ulong(blk) * 16ull;
        const uint4 raw = *reinterpret_cast<device const uint4*>(B_data + w_off);

        const uchar e = B_scales[s_row_base + blk];
        const float w_scale = select(as_type<float>(uint(e) << 23u),
                                     as_type<float>(0x00400000u),
                                     e == 0u);

        const uint k_base = blk * 32u;
        if constexpr (BM == 1) {
            const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(
                A_ptr + grain_offset_2d(m0, p.A_stride, k_base));
            float4 d4 = float4(x4[0]) * grain_fp4_u16_scaled_f32(raw.x);
            d4 = fma(float4(x4[1]), grain_fp4_u16_scaled_f32(raw.x >> 16u), d4);
            d4 = fma(float4(x4[2]), grain_fp4_u16_scaled_f32(raw.y), d4);
            d4 = fma(float4(x4[3]), grain_fp4_u16_scaled_f32(raw.y >> 16u), d4);
            d4 = fma(float4(x4[4]), grain_fp4_u16_scaled_f32(raw.z), d4);
            d4 = fma(float4(x4[5]), grain_fp4_u16_scaled_f32(raw.z >> 16u), d4);
            d4 = fma(float4(x4[6]), grain_fp4_u16_scaled_f32(raw.w), d4);
            d4 = fma(float4(x4[7]), grain_fp4_u16_scaled_f32(raw.w >> 16u), d4);
            const float d = ((d4.x + d4.y) + (d4.z + d4.w)) * 16384.0f;
            acc[0] = fma(d, w_scale, acc[0]);
        } else {
            const float4 w0 = grain_fp4_u16_scaled_f32(raw.x);
            const float4 w1 = grain_fp4_u16_scaled_f32(raw.x >> 16u);
            const float4 w2 = grain_fp4_u16_scaled_f32(raw.y);
            const float4 w3 = grain_fp4_u16_scaled_f32(raw.y >> 16u);
            const float4 w4 = grain_fp4_u16_scaled_f32(raw.z);
            const float4 w5 = grain_fp4_u16_scaled_f32(raw.z >> 16u);
            const float4 w6 = grain_fp4_u16_scaled_f32(raw.w);
            const float4 w7 = grain_fp4_u16_scaled_f32(raw.w >> 16u);
            GRAIN_UNROLL_FULL
            for (int bm = 0; bm < BM; ++bm) {
                const uint gm = m0 + uint(bm);
                if (gm < p.M) {
                    const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(
                        A_ptr + grain_offset_2d(gm, p.A_stride, k_base));
                    float4 d4 = float4(x4[0]) * w0;
                    d4 = fma(float4(x4[1]), w1, d4);
                    d4 = fma(float4(x4[2]), w2, d4);
                    d4 = fma(float4(x4[3]), w3, d4);
                    d4 = fma(float4(x4[4]), w4, d4);
                    d4 = fma(float4(x4[5]), w5, d4);
                    d4 = fma(float4(x4[6]), w6, d4);
                    d4 = fma(float4(x4[7]), w7, d4);
                    const float d = ((d4.x + d4.y) + (d4.z + d4.w)) * 16384.0f;
                    acc[bm] = fma(d, w_scale, acc[bm]);
                }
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

template [[host_name("qmv4_mxfp4_bm1")]] kernel void qmv4_mxfp4_impl<1>(
    device const bfloat*, device const uchar*, device const uchar*, device float*,
    constant GrainQmvParams&, uint2, uint, uint);
template [[host_name("qmv4_mxfp4_bm2")]] kernel void qmv4_mxfp4_impl<2>(
    device const bfloat*, device const uchar*, device const uchar*, device float*,
    constant GrainQmvParams&, uint2, uint, uint);
template [[host_name("qmv4_mxfp4_bm4")]] kernel void qmv4_mxfp4_impl<4>(
    device const bfloat*, device const uchar*, device const uchar*, device float*,
    constant GrainQmvParams&, uint2, uint, uint);
template [[host_name("qmv4_mxfp4_bm8")]] kernel void qmv4_mxfp4_impl<8>(
    device const bfloat*, device const uchar*, device const uchar*, device float*,
    constant GrainQmvParams&, uint2, uint, uint);
