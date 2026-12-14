#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/sampling.h"

using namespace metal;

GRAIN_INLINE uint grain_lp_f32_to_ordered(float f) {
    const uint bits = as_type<uint>(f);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Computes exact raw pre-filter FP32 log_softmax over full vocab (e.g. V=151936),
// extracts exact top-K (20 or 128) (token_id, logprob_f32_bits) sorted descending by
// logit (ties broken by ascending token_id), and writes ABI 6 `completion_logprobs`:
//   int32[2, C, T, 2 + 2*K]  (42 int32s for K=20; 258 int32s for K=128)
// indexed by frame_index[0] & 1, slot_ids[b], and p.step_t.
//
// Uses 4-pass radix select in 1 KiB TG memory -> 100% exact even under ties or
// adversarial index placement, with zero device scratch memory!
//
// Dispatch:
//   threadgroupsPerGrid   = (B, 1, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void logprobs_topk_f32(
    device const float* logits              [[buffer(0)]], // [B, logits_stride] raw pre-filter logits
    device const int* chosen_tokens         [[buffer(1)]], // [B]
    device const uint* slot_ids             [[buffer(2)]], // [B]
    device const uint* active_mask          [[buffer(3)]], // [B]
    device const int* frame_index           [[buffer(4)]], // [1]
    device int* completion_logprobs         [[buffer(5)]], // [2, C, T, 2 + 2*top_k]
    constant GrainLogprobsParams& p         [[buffer(6)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]])
{
    const uint b = tgid;
    if (b >= p.B || p.top_k == 0u || p.top_k > 128u || p.step_t >= p.T) {
        return;
    }

    const uint slot = slot_ids[b];
    if (slot >= p.C) {
        return;
    }

    const uint frame = uint(frame_index[0]) & 1u;
    const uint K = p.top_k;
    const uint rec_ints = 2u + 2u * K;
    const ulong out_base =
        ((ulong(frame) * ulong(p.C) + ulong(slot)) * ulong(p.T) + ulong(p.step_t)) * ulong(rec_ints);

    if (active_mask[b] == 0u || p.vocab_size == 0u) {
        for (uint i = tid; i < rec_ints; i += 256u) {
            completion_logprobs[out_base + ulong(i)] = -1;
        }
        return;
    }

    const uint V = p.vocab_size;
    const uint eff_K = min(K, V);
    const ulong row_base = grain_offset_2d_u64(ulong(b), ulong(p.logits_stride), 0ull);
    const uint chunk = grain_div_ceil_u32(V, 256u);
    const uint v_start = min(tid * chunk, V);
    const uint v_end = min(v_start + chunk, V);

    threadgroup float tg_f[256];
    threadgroup uint  tg_u[256];
    threadgroup atomic_uint tg_hist[256];
    threadgroup float tg_top_vals[128];
    threadgroup uint  tg_top_ids[128];

    // 1) Exact raw max_logit across full vocab
    float local_max = -INFINITY;
    uint local_bad = 0u;
    for (uint v = v_start; v < v_end; ++v) {
        const float z = logits[row_base + ulong(v)];
        if (!isfinite(z)) {
            local_bad = 1u;
        } else {
            local_max = max(local_max, z);
        }
    }
    tg_f[tid] = local_max;
    tg_u[tid] = local_bad;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            tg_f[tid] = max(tg_f[tid], tg_f[tid + stride]);
            tg_u[tid] |= tg_u[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float max_z = tg_f[0];
    if (tg_u[0] != 0u || !isfinite(max_z)) {
        for (uint i = tid; i < rec_ints; i += 256u) {
            completion_logprobs[out_base + ulong(i)] = -1;
        }
        return;
    }

    // 2) Exact raw log-sum-exp in FP32
    float local_sum = 0.0f;
    for (uint v = v_start; v < v_end; ++v) {
        local_sum += exp(logits[row_base + ulong(v)] - max_z);
    }
    tg_f[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) tg_f[tid] += tg_f[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float lse = max_z + log(tg_f[0]);

    // 3) 4-pass radix select for exact eff_K-th largest raw logit
    uint prefix = 0u;
    uint rem_k = eff_K;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint mask_hi = (shift == 24) ? 0u : (~0u << uint(shift + 8));
        for (uint v = v_start; v < v_end; ++v) {
            const uint u = grain_lp_f32_to_ordered(logits[row_base + ulong(v)]);
            if ((u & mask_hi) == prefix) {
                const uint bin = (u >> uint(shift)) & 0xFFu;
                atomic_fetch_add_explicit(&tg_hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint acc = 0u;
            uint chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const uint c = atomic_load_explicit(&tg_hist[uint(bin)], memory_order_relaxed);
                if (acc + c >= rem_k) {
                    chosen = uint(bin);
                    rem_k -= acc;
                    break;
                }
                acc += c;
            }
            tg_u[0] = prefix | (chosen << uint(shift));
            tg_u[1] = rem_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = tg_u[0];
        rem_k = tg_u[1];
    }
    const uint tau_u = prefix;
    const uint need_ties = rem_k;

    // 4) Gather all strictly-greater elements (guaranteed < eff_K)
    if (tid == 0u) {
        atomic_store_explicit(&tg_hist[0], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint v = v_start; v < v_end; ++v) {
        const float z = logits[row_base + ulong(v)];
        if (grain_lp_f32_to_ordered(z) > tau_u) {
            const uint pos = atomic_fetch_add_explicit(&tg_hist[0], 1u, memory_order_relaxed);
            if (pos < 128u) {
                tg_top_vals[pos] = z;
                tg_top_ids[pos] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint gt_count = atomic_load_explicit(&tg_hist[0], memory_order_relaxed);

    // 5) Gather exact lowest `need_ties` token IDs tied at tau_u (ascending order!)
    if (need_ties > 0u) {
        uint local_ties = 0u;
        for (uint v = v_start; v < v_end; ++v) {
            if (grain_lp_f32_to_ordered(logits[row_base + ulong(v)]) == tau_u) {
                ++local_ties;
            }
        }
        tg_u[tid] = local_ties;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint running = 0u;
            for (uint t = 0u; t < 256u; ++t) {
                const uint c = tg_u[t];
                tg_u[t] = running; // exclusive tie offset per thread
                running += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint tie_off = tg_u[tid];
        if (tie_off < need_ties) {
            uint local_idx = 0u;
            for (uint v = v_start; v < v_end; ++v) {
                const float z = logits[row_base + ulong(v)];
                if (grain_lp_f32_to_ordered(z) == tau_u) {
                    const uint g_idx = tie_off + local_idx;
                    if (g_idx < need_ties) {
                        const uint dst = gt_count + g_idx;
                        if (dst < 128u) {
                            tg_top_vals[dst] = z;
                            tg_top_ids[dst] = v;
                        }
                    } else {
                        break;
                    }
                    ++local_idx;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6) Pad remaining slots up to 128 and sort descending by value, ascending by token_id
    if (tid < 128u && tid >= eff_K) {
        tg_top_vals[tid] = -INFINITY;
        tg_top_ids[tid] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Bitonic sort over 128 elements (7 stages, 128 threads, deterministic tie-break)
    for (uint size = 2u; size <= 128u; size <<= 1u) {
        for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
            if (tid < 128u) {
                const uint partner = tid ^ stride;
                if (partner > tid) {
                    const bool ascending_dir = ((tid & size) == 0u);
                    const float va = tg_top_vals[tid];
                    const uint  ia = tg_top_ids[tid];
                    const float vb = tg_top_vals[partner];
                    const uint  ib = tg_top_ids[partner];
                    // Desired order for ascending_dir: a comes before b iff (va > vb) || (va == vb && ia < ib)
                    const bool a_better = (va > vb) || (va == vb && ia < ib);
                    const bool swap_needed = ascending_dir ? (!a_better) : a_better;
                    if (swap_needed) {
                        tg_top_vals[tid] = vb;
                        tg_top_ids[tid] = ib;
                        tg_top_vals[partner] = va;
                        tg_top_ids[partner] = ia;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 7) Write ABI 6 completion_logprobs output slice
    if (tid == 0u) {
        const int tok = chosen_tokens[b];
        completion_logprobs[out_base + 0ull] = tok;
        if (tok >= 0 && uint(tok) < V) {
            const float lp = logits[row_base + ulong(uint(tok))] - lse;
            completion_logprobs[out_base + 1ull] = as_type<int>(lp);
        } else {
            completion_logprobs[out_base + 1ull] = as_type<int>(-INFINITY);
        }
    }
    if (tid < K) {
        if (tid < eff_K) {
            const float lp = tg_top_vals[tid] - lse;
            completion_logprobs[out_base + ulong(2u + 2u * tid)] = int(tg_top_ids[tid]);
            completion_logprobs[out_base + ulong(2u + 2u * tid + 1u)] = as_type<int>(lp);
        } else {
            completion_logprobs[out_base + ulong(2u + 2u * tid)] = -1;
            completion_logprobs[out_base + ulong(2u + 2u * tid + 1u)] = as_type<int>(-INFINITY);
        }
    }
}
