#include <metal_stdlib>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/linear.h"

using namespace metal;

// Path 8 pre-pass: bfloat -> OCP MXFP8 (E4M3 data + UE8M0 block-32 scales).
// Uses MSL 4.1 hardware metal::pack<metal_fp8_e4m3_format>.
// Output row stride is out_stride = S_elems = align_up(K, 128) elements (bytes),
// and scale row stride is scale_stride = S_elems / 32 bytes.
// Padding blocks [K..S_elems) are zero-filled with neutral scale 127 (2^0 = 1.0).
//
// Dispatch:
//   Each thread handles ONE 32-element block:
//   threadgroupsPerGrid   = (div_ceil(scale_stride, 128), M, 1)
//   threadsPerThreadgroup = (128, 1, 1)
[[kernel]] void act_pack_mxfp8(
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
    const ulong dst_byte_off = grain_offset_2d(row, p.out_stride, k_base);
    const ulong scale_off = grain_offset_2d(row, p.scale_stride, block);

    if (k_base >= p.K) {
        device ulong* dst64 = reinterpret_cast<device ulong*>(X_data + dst_byte_off);
        dst64[0] = 0ull;
        dst64[1] = 0ull;
        dst64[2] = 0ull;
        dst64[3] = 0ull;
        X_scales[scale_off] = uchar(127u);
        return;
    }

    const ulong src_base = grain_offset_2d(row, p.in_stride, k_base);
    vec<float, 8> v0, v1, v2, v3;
    float max_abs = 0.0f;

    GRAIN_UNROLL_FULL
    for (uint j = 0; j < 8u; ++j) {
        const float x0 = (k_base + j < p.K) ? float(X[src_base + j]) : 0.0f;
        const float x1 = (k_base + 8u + j < p.K) ? float(X[src_base + 8u + j]) : 0.0f;
        const float x2 = (k_base + 16u + j < p.K) ? float(X[src_base + 16u + j]) : 0.0f;
        const float x3 = (k_base + 24u + j < p.K) ? float(X[src_base + 24u + j]) : 0.0f;
        v0[j] = x0;
        v1[j] = x1;
        v2[j] = x2;
        v3[j] = x3;
        max_abs = max(max_abs, max(max(fabs(x0), fabs(x1)), max(fabs(x2), fabs(x3))));
    }

    const uchar e = grain_float_to_ue8m0_ceil(max_abs, GRAIN_FP8_E4M3_MAX);
    const float inv_s = grain_ue8m0_inv_float(e);

    const packed_metal_fp8_e4m3<8> p0 = grain_pack_fp8_e4m3_8(v0 * inv_s);
    const packed_metal_fp8_e4m3<8> p1 = grain_pack_fp8_e4m3_8(v1 * inv_s);
    const packed_metal_fp8_e4m3<8> p2 = grain_pack_fp8_e4m3_8(v2 * inv_s);
    const packed_metal_fp8_e4m3<8> p3 = grain_pack_fp8_e4m3_8(v3 * inv_s);

    device ulong* dst64 = reinterpret_cast<device ulong*>(X_data + dst_byte_off);
    dst64[0] = as_type<ulong>(p0.as_storage_type());
    dst64[1] = as_type<ulong>(p1.as_storage_type());
    dst64[2] = as_type<ulong>(p2.as_storage_type());
    dst64[3] = as_type<ulong>(p3.as_storage_type());
    X_scales[scale_off] = e;
}
