#include <metal_stdlib>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/hybrid_sidecar.h"

using namespace metal;

// Per-Layer Embedding (PLE) Gather Kernels (BF16 and OCP MXFP4):
// Gathers per-token PLE rows by `token_ids[m]` (out-of-range `< 0` or `>= vocab_size` -> 0.0f),
// multiplies by `p.scale`, and either writes (`add_to_out == 0`) or accumulates in FP32 into
// `out[m, h]` (`add_to_out != 0`).
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(H, 256), M, 1)
//   threadsPerThreadgroup = (256, 1, 1)

[[kernel]] void ple_gather_bf16(
    device const int* token_ids           [[buffer(0)]],
    device const bfloat* table            [[buffer(1)]],
    device bfloat* out                    [[buffer(2)]],
    constant GrainPleGatherParams& p      [[buffer(3)]],
    uint2 gid                             [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (m >= p.M || h >= p.H) {
        return;
    }

    const int tok = token_ids[m];
    const ulong dst_off = grain_offset_2d(m, p.out_stride, h);
    float val = 0.0f;
    if (tok >= 0 && uint(tok) < p.vocab_size) {
        val = float(table[grain_offset_2d(uint(tok), p.table_stride, h)]) * p.scale;
    }

    if (p.add_to_out != 0u) {
        out[dst_off] = bfloat(float(out[dst_off]) + val);
    } else {
        out[dst_off] = bfloat(val);
    }
}

// OCP MXFP4 (E2M1 + UE8M0 block-32) PLE Gather using zero-LUT IEEE-754 FP16 bit-identity:
//   as_type<half>(ushort(((nib & 7u) << 9u) | ((nib & 8u) << 12u))) == fp4_e2m1(nib) * 2^-14
// Rescales by 16384.0f (2^14) BEFORE multiplying by UE8M0 scale so extreme UE8M0 exponents
// (up to e=254 -> 2^127) never overflow intermediate FP32 products.
//
// Layout:
//   table_packed: uchar [vocab_size, table_stride / 2] (table_stride = align_up(H, 256))
//   table_scales: uchar [vocab_size, scale_stride]     (scale_stride = table_stride / 32)
[[kernel]] void ple_gather_mxfp4(
    device const int* token_ids           [[buffer(0)]],
    device const uchar* table_packed      [[buffer(1)]],
    device const uchar* table_scales      [[buffer(2)]],
    device bfloat* out                    [[buffer(3)]],
    constant GrainPleGatherParams& p      [[buffer(4)]],
    uint2 gid                             [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (m >= p.M || h >= p.H) {
        return;
    }

    const int tok = token_ids[m];
    const ulong dst_off = grain_offset_2d(m, p.out_stride, h);
    float val = 0.0f;
    if (tok >= 0 && uint(tok) < p.vocab_size) {
        const uint packed_row_bytes = p.table_stride >> 1u;
        const uchar packed_byte = table_packed[grain_offset_2d(uint(tok), packed_row_bytes, h >> 1u)];
        const uint nib = (uint(packed_byte) >> ((h & 1u) * 4u)) & 0x0Fu;
        const ushort hbits = ushort(((nib & 7u) << 9u) | ((nib & 8u) << 12u));
        const float fp4_val = float(as_type<half>(hbits)) * 16384.0f;
        const uchar e = table_scales[grain_offset_2d(uint(tok), p.scale_stride, h >> 5u)];
        const float sc = grain_ue8m0_to_float(e);
        val = (fp4_val * sc) * p.scale;
    }

    if (p.add_to_out != 0u) {
        out[dst_off] = bfloat(float(out[dst_off]) + val);
    } else {
        out[dst_off] = bfloat(val);
    }
}
