#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/state.h"

using namespace metal;

// ContinuationPool state copy: Init (from null row 0), Snapshot (active -> snapshot),
// and Restore (snapshot -> active) over uint8[total_rows, row_stride].
//
// Invariants:
//   - Explicit 64-bit ulong address arithmetic: ulong(row) * ulong(row_stride) + ulong(col).
//   - Every write guarded by `grain_state_row_writable(active, dst_row)` (active && dst_row > 0)
//     and `dst_row < total_rows`, guaranteeing null row 0 is 100% immutable even under
//     malicious or buggy dst_rows indices.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(row_bytes, 256 * 16), B, 1)  [or (num_chunks, B, 1)]
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void state_copy_bytes(
    device uchar* pool                  [[buffer(0)]],
    device const uint* src_rows         [[buffer(1)]],
    device const uint* dst_rows         [[buffer(2)]],
    device const uint* active_mask      [[buffer(3)]],
    constant GrainStateCopyParams& p    [[buffer(4)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint2 num_tgs                       [[threadgroups_per_grid]])
{
    const uint b = tgid.y;
    if (b >= p.B || p.row_bytes == 0u) {
        return;
    }

    const bool active = (active_mask[b] != 0u);
    const uint dst_row = dst_rows[b];
    if (!grain_state_row_writable(active, dst_row) || dst_row >= p.total_rows) {
        return;
    }

    const uint src_row = (p.mode == 0u) ? 0u : src_rows[b];
    if (src_row >= p.total_rows || src_row == dst_row) {
        return;
    }

    const ulong src_base = grain_offset_2d_u64(ulong(src_row), ulong(p.row_stride), ulong(p.region_off));
    const ulong dst_base = grain_offset_2d_u64(ulong(dst_row), ulong(p.row_stride), ulong(p.region_off));
    const uint total_threads = num_tgs.x * 256u;
    const uint gtid = tgid.x * 256u + tid;

    const bool aligned16 = ((src_base & 15ull) == 0ull) && ((dst_base & 15ull) == 0ull);
    const uint vec16_bytes = p.row_bytes & ~15u;

    if (aligned16 && vec16_bytes > 0u) {
        const uint nvec = vec16_bytes >> 4u;
        const device uint4* s4 = reinterpret_cast<device const uint4*>(pool + src_base);
        device uint4* d4 = reinterpret_cast<device uint4*>(pool + dst_base);
        for (uint v = gtid; v < nvec; v += total_threads) {
            d4[v] = s4[v];
        }
        for (uint off = vec16_bytes + gtid; off < p.row_bytes; off += total_threads) {
            pool[dst_base + ulong(off)] = pool[src_base + ulong(off)];
        }
    } else {
        for (uint off = gtid; off < p.row_bytes; off += total_threads) {
            pool[dst_base + ulong(off)] = pool[src_base + ulong(off)];
        }
    }
}
