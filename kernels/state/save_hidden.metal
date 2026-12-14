#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/state.h"

using namespace metal;

// Saves terminal token hidden vectors from hidden[M, hidden_stride] (BF16) into each active
// request's ContinuationPool `last_hidden` region at byte offset `region_off`.
//
// Invariants:
//   - Explicit 64-bit ulong stride arithmetic.
//   - Null row 0 is 100% immutable: guarded by `grain_state_row_writable(active, dst_row)`
//     and `dst_row < total_rows`.
//   - Negative or out-of-range `token_rows[b]` cleanly suppresses writes.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(H, 256), B, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void save_hidden_bf16(
    device const bfloat* hidden         [[buffer(0)]],
    device const int* token_rows        [[buffer(1)]], // [B] row index in hidden (<0 skips)
    device const uint* dst_rows         [[buffer(2)]], // [B] ContinuationPool row index (0 immutable)
    device const uint* active_mask      [[buffer(3)]], // [B]
    device uchar* pool                  [[buffer(4)]], // [total_rows, row_stride]
    constant GrainSaveHiddenParams& p   [[buffer(5)]],
    uint2 gid                           [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint b = gid.y;
    if (b >= p.B || h >= p.H) {
        return;
    }

    const bool active = (active_mask[b] != 0u);
    const uint dst_row = dst_rows[b];
    if (!grain_state_row_writable(active, dst_row) || dst_row >= p.total_rows) {
        return;
    }

    const int tok_row = token_rows[b];
    if (tok_row < 0 || uint(tok_row) >= p.M) {
        return;
    }

    const ulong src_idx = grain_offset_2d(uint(tok_row), p.hidden_stride, h);
    const ulong dst_byte_off =
        grain_offset_2d_u64(ulong(dst_row), ulong(p.row_stride), ulong(p.region_off));
    device bfloat* dst_bf = reinterpret_cast<device bfloat*>(pool + dst_byte_off);
    dst_bf[h] = hidden[src_idx];
}
