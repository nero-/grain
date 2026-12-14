#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/linear.h"

using namespace metal;

// M0.1 Streaming UMA Bandwidth Kernels (vectorized uint4 = 16 B/load-store).
// All indexing uses 64-bit ulong arithmetic to support 4 GiB+ buffers cleanly.

// Read-only streaming reduction (prevents dead-code elimination by writing 1 uint4 per TG).
[[kernel]] void bw_read_uint4(
    device const uint4* src           [[buffer(0)]],
    device uint4* sink                [[buffer(1)]],
    constant GrainBandwidthParams& p  [[buffer(2)]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tg_size                      [[threads_per_threadgroup]],
    uint num_tgs                      [[threadgroups_per_grid]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    const ulong global_tid = ulong(tgid) * ulong(tg_size) + ulong(tid);
    const ulong grid_stride = ulong(num_tgs) * ulong(tg_size);

    uint4 acc0 = uint4(0u);
    uint4 acc1 = uint4(0u);
    ulong idx = global_tid;
    const ulong step2 = grid_stride * 2ull;
    while (idx + grid_stride < p.num_vec4) {
        acc0 ^= src[idx];
        acc1 ^= src[idx + grid_stride];
        idx += step2;
    }
    if (idx < p.num_vec4) {
        acc0 ^= src[idx];
    }
    uint4 acc = acc0 ^ acc1;

    uint4 sg_acc = uint4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w));
    threadgroup uint4 tg_acc[32];
    if (lane == 0u) {
        tg_acc[simd_id] = sg_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint num_sg = (tg_size + 31u) / 32u;
        uint4 total = uint4(0u);
        for (uint s = 0; s < num_sg; ++s) {
            total += tg_acc[s];
        }
        sink[tgid] = total;
    }
}

// Write-only streaming kernel (writes 16 B/elem across full buffer).
[[kernel]] void bw_write_uint4(
    device uint4* dst                 [[buffer(0)]],
    constant GrainBandwidthParams& p  [[buffer(1)]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tg_size                      [[threads_per_threadgroup]],
    uint num_tgs                      [[threadgroups_per_grid]])
{
    const ulong global_tid = ulong(tgid) * ulong(tg_size) + ulong(tid);
    const ulong grid_stride = ulong(num_tgs) * ulong(tg_size);
    const uint tag = uint(global_tid);
    const uint4 val = uint4(tag, tag ^ 0x5A5A5A5Au, tag + 1u, tag ^ 0xA5A5A5A5u);

    for (ulong idx = global_tid; idx < p.num_vec4; idx += grid_stride) {
        dst[idx] = val;
    }
}

// Streaming copy kernel (B[i] = A[i], 32 B/elem total traffic: 16 B read + 16 B write).
[[kernel]] void bw_copy_uint4(
    device const uint4* src           [[buffer(0)]],
    device uint4* dst                 [[buffer(1)]],
    constant GrainBandwidthParams& p  [[buffer(2)]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tg_size                      [[threads_per_threadgroup]],
    uint num_tgs                      [[threadgroups_per_grid]])
{
    const ulong global_tid = ulong(tgid) * ulong(tg_size) + ulong(tid);
    const ulong grid_stride = ulong(num_tgs) * ulong(tg_size);

    for (ulong idx = global_tid; idx < p.num_vec4; idx += grid_stride) {
        dst[idx] = src[idx];
    }
}
