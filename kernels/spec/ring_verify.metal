#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/m3_spec_loop.h"

using namespace metal;

// Standard Philox-4x32-10 constants (Salmon et al. 2011; matches grain/abi/sampling.h).
#ifndef GRAIN_PHILOX_M0
#define GRAIN_PHILOX_M0 0xD2511F53u
#define GRAIN_PHILOX_M1 0xCD9E8D57u
#define GRAIN_PHILOX_W0 0x9E3779B9u
#define GRAIN_PHILOX_W1 0xBB67AE85u
#endif

GRAIN_INLINE uint grain_rv_f32_to_ordered(float f) {
    const uint bits = as_type<uint>(f);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

GRAIN_INLINE float grain_rv_ordered_to_f32(uint u) {
    const uint bits = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return as_type<float>(bits);
}

GRAIN_INLINE float grain_rv_philox_uniform(ulong seed, ulong counter) {
    uint c0 = uint(counter & 0xFFFFFFFFull);
    uint c1 = uint(counter >> 32ull);
    uint c2 = 0u;
    uint c3 = 0u;
    uint k0 = uint(seed & 0xFFFFFFFFull);
    uint k1 = uint(seed >> 32ull);

    GRAIN_UNROLL_FULL
    for (int r = 0; r < 10; ++r) {
        const uint hi0 = mulhi(GRAIN_PHILOX_M0, c0);
        const uint lo0 = GRAIN_PHILOX_M0 * c0;
        const uint hi1 = mulhi(GRAIN_PHILOX_M1, c2);
        const uint lo1 = GRAIN_PHILOX_M1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += GRAIN_PHILOX_W0;
        k1 += GRAIN_PHILOX_W1;
    }
    return (float(c0 >> 8u) + 0.5f) * (1.0f / 16777216.0f);
}

// Helper: deterministic 256-thread argmax over [0, V) with smaller-ID tie-breaking.
GRAIN_INLINE int grain_rv_argmax(
    device const float* row,
    uint V,
    uint v_start,
    uint v_end,
    uint tid,
    threadgroup float* tg_f,
    threadgroup uint* tg_u)
{
    float best_v = -INFINITY;
    uint best_id = 0xFFFFFFFFu;
    for (uint v = v_start; v < v_end; ++v) {
        const float x = row[v];
        if (!isnan(x) && (best_id == 0xFFFFFFFFu || x > best_v || (x == best_v && v < best_id))) {
            best_v = x;
            best_id = v;
        }
    }
    tg_f[tid] = best_v;
    tg_u[tid] = best_id;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const float ov = tg_f[tid + stride];
            const uint oid = tg_u[tid + stride];
            const float cv = tg_f[tid];
            const uint cid = tg_u[tid];
            if (oid != 0xFFFFFFFFu &&
                (cid == 0xFFFFFFFFu || ov > cv || (ov == cv && oid < cid))) {
                tg_f[tid] = ov;
                tg_u[tid] = oid;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint win = tg_u[0];
    return (win != 0xFFFFFFFFu) ? int(win) : 0;
}

// Helper: build filtered target distribution (temperature, top_k, top_p) for one row,
// returning max_logit, active_thresh_u, tie_limit_id, and total mass Z_final via threadgroup scratch.
GRAIN_INLINE bool grain_rv_filter_distribution(
    device const float* row,
    uint V,
    uint v_start,
    uint v_end,
    float inv_temp,
    uint top_k,
    float top_p,
    uint tid,
    threadgroup float* tg_f,
    threadgroup uint* tg_u,
    threadgroup atomic_uint* tg_hist,
    thread float& out_max_z,
    thread uint& out_thresh_u,
    thread uint& out_tie_limit,
    thread float& out_Z)
{
    // 1) Find finite max_z and count finite tokens
    float local_max = -INFINITY;
    uint local_cnt = 0u;
    for (uint v = v_start; v < v_end; ++v) {
        const float raw = row[v];
        if (isfinite(raw)) {
            const float z = raw * inv_temp;
            if (isfinite(z)) {
                local_max = max(local_max, z);
                ++local_cnt;
            }
        }
    }
    tg_f[tid] = local_max;
    tg_u[tid] = local_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            tg_f[tid] = max(tg_f[tid], tg_f[tid + stride]);
            tg_u[tid] += tg_u[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float max_z = tg_f[0];
    const uint total_cnt = tg_u[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (total_cnt == 0u || !isfinite(max_z)) {
        out_max_z = 0.0f;
        out_thresh_u = 0u;
        out_tie_limit = V;
        out_Z = 0.0f;
        return false;
    }

    // 2) Exact top_k via 4-pass radix select when 0 < top_k < total_cnt
    uint thresh_u = 0u;
    uint tie_limit = V;
    bool has_tie_cap = false;
    uint max_ties = 0u;

    if (top_k > 0u && top_k < total_cnt) {
        uint prefix = 0u;
        uint rem_k = top_k;
        for (int shift = 24; shift >= 0; shift -= 8) {
            atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint mask_hi = (shift == 24) ? 0u : (~0u << uint(shift + 8));
            for (uint v = v_start; v < v_end; ++v) {
                const float raw = row[v];
                if (isfinite(raw)) {
                    const float z = raw * inv_temp;
                    if (isfinite(z)) {
                        const uint u = grain_rv_f32_to_ordered(z);
                        if ((u & mask_hi) == prefix) {
                            const uint bin = (u >> uint(shift)) & 0xFFu;
                            atomic_fetch_add_explicit(&tg_hist[bin], 1u, memory_order_relaxed);
                        }
                    }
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
        thresh_u = prefix;
        has_tie_cap = true;
        max_ties = rem_k;
    }

    if (has_tie_cap) {
        uint local_ties = 0u;
        for (uint v = v_start; v < v_end; ++v) {
            const float raw = row[v];
            if (isfinite(raw)) {
                const float z = raw * inv_temp;
                if (isfinite(z) && grain_rv_f32_to_ordered(z) == thresh_u) {
                    ++local_ties;
                }
            }
        }
        tg_u[tid] = local_ties;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint running = 0u;
            uint target_tid = 256u;
            uint rem_in_tid = 0u;
            for (uint t = 0u; t < 256u; ++t) {
                const uint c = tg_u[t];
                if (running + c >= max_ties) {
                    target_tid = t;
                    rem_in_tid = max_ties - running;
                    break;
                }
                running += c;
            }
            tg_u[0] = target_tid;
            tg_u[1] = rem_in_tid;
            tg_u[2] = V;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == tg_u[0]) {
            uint need = tg_u[1];
            uint seen = 0u;
            for (uint v = v_start; v < v_end; ++v) {
                const float raw = row[v];
                if (isfinite(raw)) {
                    const float z = raw * inv_temp;
                    if (isfinite(z) && grain_rv_f32_to_ordered(z) == thresh_u) {
                        ++seen;
                        if (seen == need) {
                            tg_u[2] = v + 1u;
                            break;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tie_limit = tg_u[2];
    }

    // 3) Exact top_p nucleus filter when 0 < top_p < 1
    if (top_p > 0.0f && top_p < 1.0f) {
        float local_sum = 0.0f;
        for (uint v = v_start; v < v_end; ++v) {
            const float raw = row[v];
            if (isfinite(raw)) {
                const float z = raw * inv_temp;
                if (isfinite(z)) {
                    const uint u = grain_rv_f32_to_ordered(z);
                    if (u > thresh_u || (u == thresh_u && v < tie_limit)) {
                        local_sum += exp(z - max_z);
                    }
                }
            }
        }
        tg_f[tid] = local_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) tg_f[tid] += tg_f[tid + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float target_mass = top_p * tg_f[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint lo_u = thresh_u;
        uint hi_u = grain_rv_f32_to_ordered(max_z);
        for (int it = 0; it < 32 && lo_u < hi_u; ++it) {
            const uint mid_u = lo_u + ((hi_u - lo_u + 1u) >> 1u);
            float local_ge = 0.0f;
            for (uint v = v_start; v < v_end; ++v) {
                const float raw = row[v];
                if (isfinite(raw)) {
                    const float z = raw * inv_temp;
                    if (isfinite(z)) {
                        const uint u = grain_rv_f32_to_ordered(z);
                        const bool in_set = (u > thresh_u) || (u == thresh_u && v < tie_limit);
                        if (in_set && u >= mid_u) {
                            local_ge += exp(z - max_z);
                        }
                    }
                }
            }
            tg_f[tid] = local_ge;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride) tg_f[tid] += tg_f[tid + stride];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tg_f[0] >= target_mass) {
                lo_u = mid_u;
            } else {
                hi_u = mid_u - 1u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lo_u > thresh_u) {
            thresh_u = lo_u;
            float local_gt = 0.0f;
            for (uint v = v_start; v < v_end; ++v) {
                const float raw = row[v];
                if (isfinite(raw)) {
                    const float z = raw * inv_temp;
                    if (isfinite(z) && grain_rv_f32_to_ordered(z) > thresh_u) {
                        local_gt += exp(z - max_z);
                    }
                }
            }
            tg_f[tid] = local_gt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride) tg_f[tid] += tg_f[tid + stride];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float gt_mass = tg_f[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tie_val = exp(grain_rv_ordered_to_f32(thresh_u) - max_z);
            const float rem_mass = max(0.0f, target_mass - gt_mass);
            const uint need_ties = (tie_val > 0.0f) ? max(1u, uint(ceil(rem_mass / tie_val))) : 1u;

            uint local_ties = 0u;
            for (uint v = v_start; v < v_end; ++v) {
                const float raw = row[v];
                if (isfinite(raw)) {
                    const float z = raw * inv_temp;
                    if (isfinite(z) && grain_rv_f32_to_ordered(z) == thresh_u) {
                        ++local_ties;
                    }
                }
            }
            tg_u[tid] = local_ties;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint running = 0u;
                uint target_tid = 256u;
                uint rem_in_tid = 0u;
                for (uint t = 0u; t < 256u; ++t) {
                    const uint c = tg_u[t];
                    if (running + c >= need_ties) {
                        target_tid = t;
                        rem_in_tid = need_ties - running;
                        break;
                    }
                    running += c;
                }
                tg_u[0] = target_tid;
                tg_u[1] = rem_in_tid;
                tg_u[2] = V;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == tg_u[0]) {
                uint need = tg_u[1];
                uint seen = 0u;
                for (uint v = v_start; v < v_end; ++v) {
                    const float raw = row[v];
                    if (isfinite(raw)) {
                        const float z = raw * inv_temp;
                        if (isfinite(z) && grain_rv_f32_to_ordered(z) == thresh_u) {
                            ++seen;
                            if (seen == need) {
                                tg_u[2] = v + 1u;
                                break;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tie_limit = tg_u[2];
        }
    }

    // 4) Final filtered mass Z
    float local_mass = 0.0f;
    for (uint v = v_start; v < v_end; ++v) {
        const float raw = row[v];
        if (isfinite(raw)) {
            const float z = raw * inv_temp;
            if (isfinite(z)) {
                const uint u = grain_rv_f32_to_ordered(z);
                if (u > thresh_u || (u == thresh_u && v < tie_limit)) {
                    local_mass += exp(z - max_z);
                }
            }
        }
    }
    tg_f[tid] = local_mass;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) tg_f[tid] += tg_f[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    out_max_z = max_z;
    out_thresh_u = thresh_u;
    out_tie_limit = tie_limit;
    out_Z = tg_f[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return (out_Z > 0.0f && isfinite(out_Z));
}

// Helper: deterministic ascending-ID CDF draw from filtered distribution (optionally excluding `exclude_tok`).
GRAIN_INLINE int grain_rv_cdf_sample(
    device const float* row,
    uint V,
    uint v_start,
    uint v_end,
    float inv_temp,
    float max_z,
    uint thresh_u,
    uint tie_limit,
    int exclude_tok,
    float u_draw,
    uint tid,
    threadgroup float* tg_f,
    threadgroup uint* tg_u)
{
    float local_mass = 0.0f;
    for (uint v = v_start; v < v_end; ++v) {
        if (int(v) == exclude_tok) {
            continue;
        }
        const float raw = row[v];
        if (isfinite(raw)) {
            const float z = raw * inv_temp;
            if (isfinite(z)) {
                const uint u = grain_rv_f32_to_ordered(z);
                if (u > thresh_u || (u == thresh_u && v < tie_limit)) {
                    local_mass += exp(z - max_z);
                }
            }
        }
    }
    tg_f[tid] = local_mass;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float running = 0.0f;
        uint last_nz = 256u;
        for (uint t = 0u; t < 256u; ++t) {
            const float m = tg_f[t];
            if (m > 0.0f) {
                last_nz = t;
            }
            tg_f[t] = running;
            running += m;
        }
        if (!(running > 0.0f) || last_nz == 256u) {
            tg_u[0] = 256u;
            tg_u[1] = (exclude_tok >= 0 && uint(exclude_tok) < V) ? uint(exclude_tok) : 0u;
        } else {
            const float target = u_draw * running;
            uint chosen_tid = last_nz;
            for (uint t = 0u; t < 256u; ++t) {
                const float end_t = (t + 1u < 256u) ? tg_f[t + 1u] : running;
                if (target < end_t && end_t > tg_f[t]) {
                    chosen_tid = t;
                    break;
                }
            }
            tg_u[0] = chosen_tid;
            tg_f[0] = target - tg_f[chosen_tid];
            tg_u[1] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_u[0] == 256u) {
        return int(tg_u[1]);
    }
    if (tid == tg_u[0]) {
        const float rem_target = tg_f[0];
        float cdf = 0.0f;
        uint picked = 0u;
        for (uint v = v_start; v < v_end; ++v) {
            if (int(v) == exclude_tok) {
                continue;
            }
            const float raw = row[v];
            if (isfinite(raw)) {
                const float z = raw * inv_temp;
                if (isfinite(z)) {
                    const uint u = grain_rv_f32_to_ordered(z);
                    if (u > thresh_u || (u == thresh_u && v < tie_limit)) {
                        const float prob = exp(z - max_z);
                        if (prob > 0.0f) {
                            picked = v;
                            cdf += prob;
                            if (cdf > rem_target) {
                                break;
                            }
                        }
                    }
                }
            }
        }
        tg_u[1] = picked;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return int(tg_u[1]);
}

// ===========================================================================
// Launch 1: ring_verify_accept (Zero-copy 10-entry rotated ring verify #120)
// ===========================================================================
//
// Compares target logits [B, max_draft_tokens + 1, logits_stride] against K_b drafted
// tokens (`K_b = min(draft_counts[b], max_draft_tokens)`, K <= 8):
//   - `temperature == 0.0f`: exact greedy argmax verify (smaller-ID tie-breaking)
//   - `temperature > 0.0f` : batch-invariant Philox-4x32-10 rejection sampling +
//                            residual/bonus sampling (bit-identical B=1 vs B=4!)
//   - Strictly masks `token_id >= valid_vocab_size`
//   - Outputs `out_accepted_count[b] in [1, K_b + 1]` and `out_emitted_tokens[b, 0..K_max]`
//
// Dispatch:
//   threadgroupsPerGrid   = (B, 1, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void ring_verify_accept(
    device const float* target_logits    [[buffer(0)]], // [B, max_draft_tokens + 1, logits_stride]
    device const int* draft_tokens       [[buffer(1)]], // [B, max_draft_tokens]
    device const float* draft_probs      [[buffer(2)]], // [B, max_draft_tokens]
    device const uint* draft_counts      [[buffer(3)]], // [B]
    device const int* slot_ids           [[buffer(4)]], // [B]
    device const ulong* rng_seeds        [[buffer(5)]], // [num_state_rows]
    device ulong* rng_counters           [[buffer(6)]], // [num_state_rows]
    device uint* out_accepted_count      [[buffer(7)]], // [B]
    device int* out_emitted_tokens       [[buffer(8)]], // [B, max_draft_tokens + 1]
    constant GrainRingVerifyParams& p    [[buffer(9)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]])
{
    const uint b = tgid;
    if (b >= p.B || p.vocab_size == 0u) {
        return;
    }

    const uint K_max = min(p.max_draft_tokens, 8u);
    const uint K_b = min(draft_counts[b], K_max);
    const uint V = (p.valid_vocab_size > 0u) ? min(p.valid_vocab_size, p.vocab_size) : p.vocab_size;
    const uint emit_stride = K_max + 1u;
    const ulong emit_base = ulong(b) * ulong(emit_stride);
    const ulong draft_base = ulong(b) * ulong(K_max);

    const uint chunk = grain_div_ceil_u32(V, 256u);
    const uint v_start = min(tid * chunk, V);
    const uint v_end = min(v_start + chunk, V);

    threadgroup float tg_f[256];
    threadgroup uint  tg_u[256];
    threadgroup atomic_uint tg_hist[256];
    threadgroup int   tg_emit[16];
    threadgroup uint  tg_accepted;

    if (tid == 0u) {
        tg_accepted = 1u;
        for (uint i = 0u; i < 16u; ++i) {
            tg_emit[i] = -1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!(p.temperature > 0.0f)) {
        // Exact greedy verification
        for (uint step = 0u; step <= K_b; ++step) {
            const ulong row_idx = ulong(b) * ulong(K_max + 1u) + ulong(step);
            device const float* row = target_logits + row_idx * ulong(p.logits_stride);
            const int argmax_id = grain_rv_argmax(row, V, v_start, v_end, tid, tg_f, tg_u);

            if (step < K_b) {
                const int drafted = draft_tokens[draft_base + step];
                if (argmax_id == drafted) {
                    if (tid == 0u) {
                        tg_emit[step] = argmax_id;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    if (tid == 0u) {
                        tg_emit[step] = argmax_id;
                        tg_accepted = step + 1u;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    break;
                }
            } else {
                if (tid == 0u) {
                    tg_emit[K_b] = argmax_id;
                    tg_accepted = K_b + 1u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        // Batch-invariant Philox-4x32-10 rejection + residual/bonus sampling
        const int slot_i = slot_ids[b];
        const bool valid_slot = (slot_i >= 0) &&
                                (uint(slot_i) != p.null_row_index) &&
                                (uint(slot_i) < p.num_state_rows);
        const ulong seed = valid_slot ? rng_seeds[uint(slot_i)] : 0ull;
        const ulong ctr  = valid_slot ? rng_counters[uint(slot_i)] : 0ull;
        const float inv_temp = 1.0f / p.temperature;

        for (uint step = 0u; step <= K_b; ++step) {
            const ulong row_idx = ulong(b) * ulong(K_max + 1u) + ulong(step);
            device const float* row = target_logits + row_idx * ulong(p.logits_stride);

            float max_z = 0.0f;
            uint thresh_u = 0u;
            uint tie_limit = V;
            float Z = 0.0f;
            const bool ok = grain_rv_filter_distribution(
                row, V, v_start, v_end, inv_temp, p.top_k, p.top_p,
                tid, tg_f, tg_u, tg_hist, max_z, thresh_u, tie_limit, Z);

            if (!ok) {
                const int fb = grain_rv_argmax(row, V, v_start, v_end, tid, tg_f, tg_u);
                if (tid == 0u) {
                    tg_emit[step] = fb;
                    tg_accepted = step + 1u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                break;
            }

            if (step < K_b) {
                const int d = draft_tokens[draft_base + step];
                bool accepted = false;
                if (tid == 0u) {
                    float p_d = 0.0f;
                    if (d >= 0 && uint(d) < V) {
                        const float raw = row[uint(d)];
                        if (isfinite(raw)) {
                            const float z = raw * inv_temp;
                            if (isfinite(z)) {
                                const uint u = grain_rv_f32_to_ordered(z);
                                if (u > thresh_u || (u == thresh_u && uint(d) < tie_limit)) {
                                    p_d = exp(z - max_z) / Z;
                                }
                            }
                        }
                    }
                    const float q_d = draft_probs[draft_base + step];
                    const float u_acc = grain_rv_philox_uniform(seed, ctr + ulong(step));
                    accepted = (p_d > 0.0f) && (q_d <= 0.0f || (u_acc * q_d <= p_d));
                    tg_u[255] = accepted ? 1u : 0u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                accepted = (tg_u[255] != 0u);

                if (accepted) {
                    if (tid == 0u) {
                        tg_emit[step] = d;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    const float u_res = grain_rv_philox_uniform(seed, ctr + ulong(K_max));
                    const int res_tok = grain_rv_cdf_sample(
                        row, V, v_start, v_end, inv_temp, max_z, thresh_u, tie_limit,
                        d, u_res, tid, tg_f, tg_u);
                    if (tid == 0u) {
                        tg_emit[step] = res_tok;
                        tg_accepted = step + 1u;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    break;
                }
            } else {
                // Bonus token after all K_b draft tokens were accepted
                const float u_bonus = grain_rv_philox_uniform(seed, ctr + ulong(K_max));
                const int bonus_tok = grain_rv_cdf_sample(
                    row, V, v_start, v_end, inv_temp, max_z, thresh_u, tie_limit,
                    -1, u_bonus, tid, tg_f, tg_u);
                if (tid == 0u) {
                    tg_emit[K_b] = bonus_tok;
                    tg_accepted = K_b + 1u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Advance per-slot Philox counter deterministically (STRICT null-row-0 immutability!)
        if (tid == 0u && valid_slot) {
            rng_counters[uint(slot_i)] = ctr + ulong(K_max) + 1ull;
        }
    }

    if (tid == 0u) {
        const uint acc = tg_accepted;
        out_accepted_count[b] = acc;
        for (uint i = 0u; i <= K_max; ++i) {
            out_emitted_tokens[emit_base + i] = (i < acc) ? tg_emit[i] : -1;
        }
    }
}

// ===========================================================================
// Launch 2: ring_commit_advance (Zero-copy rotated ring pointer advance)
// ===========================================================================
//
// Rotates `ring_head = (ring_head + accepted_count) % ring_capacity`, updates
// `ring_count = min(ring_count + accepted_count, ring_capacity)`, and writes
// accepted token positions & IDs into the rotated ring metadata without copying
// historical KV/state rows. STRICT null-row-0 immutability!
//
// Dispatch:
//   threadgroupsPerGrid   = (B, 1, 1)
//   threadsPerThreadgroup = (32, 1, 1)
[[kernel]] void ring_commit_advance(
    device const int* slot_ids           [[buffer(0)]], // [B]
    device const uint* accepted_count    [[buffer(1)]], // [B]
    device const int* emitted_tokens     [[buffer(2)]], // [B, max_draft_tokens + 1]
    device const int* base_positions     [[buffer(3)]], // [B]
    device uint* ring_head               [[buffer(4)]], // [num_state_rows]
    device uint* ring_count              [[buffer(5)]], // [num_state_rows]
    device int* ring_token_pos           [[buffer(6)]], // [num_state_rows, ring_capacity]
    device int* ring_token_ids           [[buffer(7)]], // [num_state_rows, ring_capacity]
    device uint* ring_valid              [[buffer(8)]], // [num_state_rows, ring_capacity]
    constant GrainRingVerifyParams& p    [[buffer(9)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]])
{
    const uint b = tgid;
    if (b >= p.B || p.ring_capacity == 0u) {
        return;
    }

    const int slot_i = slot_ids[b];
    if (slot_i < 0 || uint(slot_i) == p.null_row_index || uint(slot_i) >= p.num_state_rows) {
        return;
    }

    const uint slot = uint(slot_i);
    const uint cap = p.ring_capacity;
    const uint K_max = min(p.max_draft_tokens, 8u);
    const uint acc = min(accepted_count[b], min(K_max + 1u, cap));
    const uint old_head = ring_head[slot] % cap;
    const uint old_count = ring_count[slot];
    const int base_pos = base_positions[b];
    const ulong ring_base = ulong(slot) * ulong(cap);
    const ulong emit_base = ulong(b) * ulong(K_max + 1u);

    if (tid < acc) {
        const uint ring_idx = (old_head + tid) % cap;
        ring_token_pos[ring_base + ring_idx] = base_pos + int(tid);
        ring_token_ids[ring_base + ring_idx] = emitted_tokens[emit_base + tid];
        ring_valid[ring_base + ring_idx] = 1u;
    }

    if (tid == 0u) {
        ring_head[slot] = (old_head + acc) % cap;
        ring_count[slot] = min(old_count + acc, cap);
    }
}

// ===========================================================================
// Launch 3: ring_rollback_discard (O(1) rejected candidate slot invalidation)
// ===========================================================================
//
// Marks rejected candidate ring slots (`accepted_count..K_b`) invalid in O(1)
// directly ahead of the post-commit `ring_head`, without touching committed
// entries or null-row-0.
//
// Dispatch:
//   threadgroupsPerGrid   = (B, 1, 1)
//   threadsPerThreadgroup = (32, 1, 1)
[[kernel]] void ring_rollback_discard(
    device const int* slot_ids           [[buffer(0)]], // [B]
    device const uint* accepted_count    [[buffer(1)]], // [B]
    device const uint* draft_counts      [[buffer(2)]], // [B]
    device const uint* ring_head         [[buffer(3)]], // [num_state_rows] (post-commit head)
    device int* ring_token_pos           [[buffer(4)]], // [num_state_rows, ring_capacity]
    device int* ring_token_ids           [[buffer(5)]], // [num_state_rows, ring_capacity]
    device uint* ring_valid              [[buffer(6)]], // [num_state_rows, ring_capacity]
    constant GrainRingVerifyParams& p    [[buffer(7)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]])
{
    const uint b = tgid;
    if (b >= p.B || p.ring_capacity == 0u) {
        return;
    }

    const int slot_i = slot_ids[b];
    if (slot_i < 0 || uint(slot_i) == p.null_row_index || uint(slot_i) >= p.num_state_rows) {
        return;
    }

    const uint slot = uint(slot_i);
    const uint cap = p.ring_capacity;
    const uint K_max = min(p.max_draft_tokens, 8u);
    const uint total_cand = min(draft_counts[b], K_max) + 1u;
    const uint acc = min(accepted_count[b], total_cand);
    const uint num_reject = total_cand - acc;

    if (tid < num_reject) {
        const uint head_after = ring_head[slot] % cap;
        const uint ring_idx = (head_after + tid) % cap;
        const ulong ring_base = ulong(slot) * ulong(cap);
        ring_valid[ring_base + ring_idx] = 0u;
        ring_token_pos[ring_base + ring_idx] = -1;
        ring_token_ids[ring_base + ring_idx] = -1;
    }
}
