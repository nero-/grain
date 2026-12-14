#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/state.h"

using namespace metal;

// Row Gather / Embedding Lookup (BF16):
//   dst[i, h] = src[indices[i], h]  for i in [0..count), h in [0..H)
// Used for both token embedding lookup (`token_ids: int32[M] -> hidden: bfloat[M, H]`)
// and TerminalPrefill / Mixed terminal-row hidden extraction (`hidden[M, H] -> term[B, H]`).
// Negative or out-of-range indices cleanly write 0.0f so poisoned outputs are overwritten.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(H, 256), count, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void gather_rows_bf16(
    device const bfloat* src            [[buffer(0)]],
    device const int* indices           [[buffer(1)]],
    device bfloat* dst                  [[buffer(2)]],
    constant GrainGatherRowsParams& p   [[buffer(3)]],
    uint2 gid                           [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint i = gid.y;
    if (i >= p.count || i >= p.num_dst_rows || h >= p.H) {
        return;
    }

    const int src_row = indices[i];
    const ulong dst_off = grain_offset_2d(i, p.dst_stride, h);
    if (src_row < 0 || uint(src_row) >= p.num_src_rows) {
        dst[dst_off] = bfloat(0.0f);
        return;
    }
    const ulong src_off = grain_offset_2d(uint(src_row), p.src_stride, h);
    dst[dst_off] = src[src_off];
}

// Row Scatter (BF16):
//   dst[dst_indices[i], h] = src[i, h]  for i in [0..count), h in [0..H)
// Negative or out-of-range dst_indices[i] cleanly suppress writes.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(H, 256), count, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void scatter_rows_bf16(
    device const bfloat* src            [[buffer(0)]],
    device const int* dst_indices       [[buffer(1)]],
    device bfloat* dst                  [[buffer(2)]],
    constant GrainGatherRowsParams& p   [[buffer(3)]],
    uint2 gid                           [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint i = gid.y;
    if (i >= p.count || i >= p.num_src_rows || h >= p.H) {
        return;
    }

    const int dst_row = dst_indices[i];
    if (dst_row < 0 || uint(dst_row) >= p.num_dst_rows) {
        return;
    }
    const ulong src_off = grain_offset_2d(i, p.src_stride, h);
    const ulong dst_off = grain_offset_2d(uint(dst_row), p.dst_stride, h);
    dst[dst_off] = src[src_off];
}
