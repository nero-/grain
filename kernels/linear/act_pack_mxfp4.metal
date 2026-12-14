#include <metal_stdlib>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/linear.h"

using namespace metal;

// Path 7 pre-pass: bfloat -> OCP MXFP4 (E2M1 data + UE8M0 block-32 scales).
// Uses MSL 4.1 hardware metal::pack<metal_fp4_e2m1_format>.
// Output row stride is out_stride = S_elems = align_up(K, 256) elements (S_elems/2 bytes),
// and scale row stride is scale_stride = S_elems / 32 bytes.
// Padding blocks [K..S_elems) are zero-filled with neutral scale 127 (2^0 = 1.0).
//
// Dispatch:
//   Each thread handles ONE 32-element block:
//   threadgroupsPerGrid   = (div_ceil(scale_stride, 128), M, 1)
//   threadsPerThreadgroup = (128, 1, 1)
[[kernel]] void act_pack_mxfp4(
    device const bfloat* X         [[buffer(0)]],
    device uchar* X_data           [[buffer(1)]],
    device uchar* X_scales         [[buffer(2)]],
    constant GrainActPrepParams& p [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    const uint row = tgid.y;
    const uint block = tgid.x * 128u + tid;
    if (row >= p.M || block >= p.scale_stride) {
        return;
    }

    const uint k_base = block * 32u;
    const uint data_row_bytes = p.out_stride / 2u;
    const ulong dst_byte_off = grain_offset_2d(row, data_row_bytes, block * 16u);
    const ulong scale_off = grain_offset_2d(row, p.scale_stride, block);

    if (k_base >= p.K) {
        *reinterpret_cast<device ulong*>(X_data + dst_byte_off) = 0ull;
        *reinterpret_cast<device ulong*>(X_data + dst_byte_off + 8u) = 0ull;
        X_scales[scale_off] = uchar(127u);
        return;
    }

    const ulong src_base = grain_offset_2d(row, p.in_stride, k_base);
    vec<float, 16> lo;
    vec<float, 16> hi;
    float max_abs = 0.0f;

    GRAIN_UNROLL_FULL
    for (uint j = 0; j < 16u; ++j) {
        const float v = (k_base + j < p.K) ? float(X[src_base + j]) : 0.0f;
        lo[j] = v;
        max_abs = max(max_abs, fabs(v));
    }
    GRAIN_UNROLL_FULL
    for (uint j = 0; j < 16u; ++j) {
        const float v = (k_base + 16u + j < p.K) ? float(X[src_base + 16u + j]) : 0.0f;
        hi[j] = v;
        max_abs = max(max_abs, fabs(v));
    }

    const uchar e = grain_float_to_ue8m0_ceil(max_abs, GRAIN_FP4_E2M1_MAX);
    const float inv_s = grain_ue8m0_inv_float(e);

    const packed_metal_fp4_e2m1<16> p_lo = grain_pack_fp4_16(lo * inv_s);
    const packed_metal_fp4_e2m1<16> p_hi = grain_pack_fp4_16(hi * inv_s);

    *reinterpret_cast<device ulong*>(X_data + dst_byte_off) = as_type<ulong>(p_lo.as_storage_type());
    *reinterpret_cast<device ulong*>(X_data + dst_byte_off + 8u) = as_type<ulong>(p_hi.as_storage_type());
    X_scales[scale_off] = e;
}
