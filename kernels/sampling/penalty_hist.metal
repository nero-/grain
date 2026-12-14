#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/sampling.h"

using namespace metal;

// Initializes per-slot uint32[C, hist_stride] penalty histograms on prompt admission
// (including prefix hits): zeroes the slot's histogram, issues a device barrier,
// and atomically counts all prompt tokens in [prompt_offsets[b], prompt_offsets[b] + prompt_lengths[b]).
// Strictly guarded on `active && slot < C`.
//
// Dispatch:
//   threadgroupsPerGrid   = (B, 1, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void penalty_hist_init(
    device atomic_uint* penalty_hist        [[buffer(0)]],
    device const int* prompt_tokens         [[buffer(1)]],
    device const uint* prompt_offsets       [[buffer(2)]],
    device const uint* prompt_lengths       [[buffer(3)]],
    device const uint* slot_ids             [[buffer(4)]],
    device const uint* active_mask          [[buffer(5)]],
    constant GrainPenaltyHistParams& p      [[buffer(6)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]])
{
    const uint b = tgid;
    if (b >= p.B) {
        return;
    }
    const bool active = (active_mask[b] != 0u);
    const uint slot = slot_ids[b];
    if (!active || slot >= p.C) {
        return;
    }

    const ulong slot_base = grain_offset_2d_u64(ulong(slot), ulong(p.hist_stride), 0ull);

    // 1) Zero entire slot histogram (overwrites any prior or poisoned counts)
    for (uint v = tid; v < p.vocab_size; v += 256u) {
        atomic_store_explicit(penalty_hist + slot_base + ulong(v), 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);

    // 2) Accumulate prompt tokens (including prefix hits)
    const uint p_off = prompt_offsets[b];
    const uint p_len = prompt_lengths[b];
    for (uint i = tid; i < p_len; i += 256u) {
        const int tok = prompt_tokens[p_off + i];
        if (tok >= 0 && uint(tok) < p.vocab_size) {
            atomic_fetch_add_explicit(penalty_hist + slot_base + ulong(uint(tok)), 1u, memory_order_relaxed);
        }
    }
}

// Increments penalty_hist[slot, committed_tokens[b]] by 1 once per committed output token.
// Strictly guarded on `active && slot < C && token >= 0 && token < vocab_size`.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(B, 32), 1, 1)
//   threadsPerThreadgroup = (32, 1, 1)
[[kernel]] void penalty_hist_increment(
    device atomic_uint* penalty_hist        [[buffer(0)]],
    device const int* committed_tokens      [[buffer(1)]],
    device const uint* slot_ids             [[buffer(2)]],
    device const uint* active_mask          [[buffer(3)]],
    constant GrainPenaltyHistParams& p      [[buffer(4)]],
    uint gid                                [[thread_position_in_grid]])
{
    if (gid >= p.B) {
        return;
    }
    const bool active = (active_mask[gid] != 0u);
    const uint slot = slot_ids[gid];
    if (!active || slot >= p.C) {
        return;
    }
    const int tok = committed_tokens[gid];
    if (tok < 0 || uint(tok) >= p.vocab_size) {
        return;
    }
    const ulong idx = grain_offset_2d_u64(ulong(slot), ulong(p.hist_stride), ulong(uint(tok)));
    atomic_fetch_add_explicit(penalty_hist + idx, 1u, memory_order_relaxed);
}
