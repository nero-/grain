#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/sampling.h"

using namespace metal;

// Order-preserving IEEE-754 float32 <-> uint32 bijection for exact radix selection.
GRAIN_INLINE uint grain_f32_to_ordered(float f) {
    const uint bits = as_type<uint>(f);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

GRAIN_INLINE float grain_ordered_to_f32(uint u) {
    const uint bits = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return as_type<float>(bits);
}

// Standard Philox-4x32-10 (Salmon et al. 2011):
//   key     = (uint(seed), uint(seed >> 32))
//   counter = (uint(ctr), uint(ctr >> 32), 0, 0)  [subsequence 0, word offset 4 * ctr]
// Returns uniform float strictly inside (0, 1).
GRAIN_INLINE float grain_philox4x32_10_uniform(ulong seed, ulong counter) {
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

    // Map top 24 bits to strictly (0, 1) with exact midpoint offset
    return (float(c0 >> 8u) + 0.5f) * (1.0f / 16777216.0f);
}

GRAIN_INLINE bool grain_grammar_allowed(
    device const uint* grammar_mask,
    ulong mask_row_base,
    uint use_mask,
    uint v)
{
    if (use_mask == 0u) {
        return true;
    }
    const uint word = grammar_mask[mask_row_base + ulong(v >> 5u)];
    return ((word >> (v & 31u)) & 1u) != 0u;
}

GRAIN_INLINE float grain_eval_logit(
    device const float* logits,
    ulong logit_row_base,
    device const uint* penalty_hist,
    ulong hist_row_base,
    uint hist_stride,
    const GrainLaneSamplingConfig cfg,
    uint v)
{
    float x = logits[logit_row_base + ulong(v)];
    if (hist_stride > 0u) {
        const uint cnt = penalty_hist[hist_row_base + ulong(v)];
        if (cnt > 0u) {
            if (cfg.repetition_penalty != 1.0f) {
                x = (x > 0.0f) ? (x / cfg.repetition_penalty) : (x * cfg.repetition_penalty);
            }
            if (cfg.presence_penalty != 0.0f) {
                x -= cfg.presence_penalty;
            }
            if (cfg.frequency_penalty != 0.0f) {
                x -= cfg.frequency_penalty * float(cnt);
            }
        }
    }
    return x / cfg.temperature;
}

// Batch-invariant Philox-4x32-10 GPU sampler.
//
// Each batch lane `b` runs in its own independent threadgroup (256 threads), indexing
// per-slot `rng_seeds[slot]` and `rng_counters[slot]` (subsequence 0, word offset 4*counter)
// and performing fixed-order deterministic reductions over contiguous vocab chunks.
// A seeded request therefore produces BIT-IDENTICAL token IDs whether run alone at B=1
// or co-scheduled in any lane of B=4!
//
// Supports:
//   - Strict parameter & distribution validation (non-finite / zero-mass / invalid temp -> error_code != 0)
//   - Repetition, presence, and frequency penalties from per-slot penalty_hist
//   - Optional packed uint32 grammar bitmask
//   - Exact min_p, exact top_k (4-pass radix select), and exact top_p nucleus filter
//
// Dispatch:
//   threadgroupsPerGrid   = (B, 1, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void philox_sample_f32(
    device const float* logits                  [[buffer(0)]],
    device const uint* penalty_hist             [[buffer(1)]],
    device const uint* grammar_mask             [[buffer(2)]],
    device const GrainLaneSamplingConfig* cfgs  [[buffer(3)]],
    device const ulong* rng_seeds               [[buffer(4)]], // [C]
    device ulong* rng_counters                  [[buffer(5)]], // [C] (incremented +1 on active valid draw)
    device int* out_tokens                      [[buffer(6)]], // [B]
    device uint* out_errors                     [[buffer(7)]], // [B]
    constant GrainPhiloxSampleParams& p         [[buffer(8)]],
    uint tgid                                   [[threadgroup_position_in_grid]],
    uint tid                                    [[thread_index_in_threadgroup]],
    uint simd_id                                [[simdgroup_index_in_threadgroup]],
    uint lane                                   [[thread_index_in_simdgroup]])
{
    const uint b = tgid;
    if (b >= p.B) {
        return;
    }

    const GrainLaneSamplingConfig cfg = cfgs[b];
    if (cfg.active == 0u) {
        if (tid == 0u) {
            out_tokens[b] = -1;
            out_errors[b] = GRAIN_SAMPLE_OK;
        }
        return;
    }

    if (cfg.slot_id >= p.C || p.vocab_size == 0u) {
        if (tid == 0u) {
            out_tokens[b] = -1;
            out_errors[b] = GRAIN_SAMPLE_ERR_INVALID_PARAM;
        }
        return;
    }

    // Strict parameter validation (temperature > 0 required!)
    if (!(cfg.temperature > 0.0f) || !isfinite(cfg.temperature)) {
        if (tid == 0u) {
            out_tokens[b] = -1;
            out_errors[b] = GRAIN_SAMPLE_ERR_INVALID_TEMP;
        }
        return;
    }
    if (!(cfg.top_p > 0.0f) || !(cfg.top_p <= 1.0f) || !isfinite(cfg.top_p) ||
        !(cfg.min_p >= 0.0f) || !(cfg.min_p <= 1.0f) || !isfinite(cfg.min_p) ||
        !(cfg.repetition_penalty > 0.0f) || !isfinite(cfg.repetition_penalty) ||
        !isfinite(cfg.presence_penalty) || !isfinite(cfg.frequency_penalty)) {
        if (tid == 0u) {
            out_tokens[b] = -1;
            out_errors[b] = GRAIN_SAMPLE_ERR_INVALID_PARAM;
        }
        return;
    }

    const uint V = p.vocab_size;
    const ulong logit_base = grain_offset_2d_u64(ulong(b), ulong(p.logits_stride), 0ull);
    const ulong hist_base = (p.hist_stride > 0u)
        ? grain_offset_2d_u64(ulong(cfg.slot_id), ulong(p.hist_stride), 0ull)
        : 0ull;
    const ulong mask_base = (cfg.use_grammar_mask != 0u)
        ? grain_offset_2d_u64(ulong(b), ulong(p.mask_stride_words), 0ull)
        : 0ull;

    // Contiguous token block per thread -> exact ascending token-ID reduction & CDF order!
    const uint chunk = grain_div_ceil_u32(V, 256u);
    const uint v_start = min(tid * chunk, V);
    const uint v_end = min(v_start + chunk, V);

    threadgroup float tg_f[256];
    threadgroup uint  tg_u[256];
    threadgroup atomic_uint tg_hist[256];

    // -----------------------------------------------------------------------
    // Pass 1: Validate finiteness, count grammar-allowed tokens, find max_logit
    // -----------------------------------------------------------------------
    float local_max = -INFINITY;
    uint local_allowed = 0u;
    uint local_nonfinite = 0u;

    for (uint v = v_start; v < v_end; ++v) {
        const float raw = logits[logit_base + ulong(v)];
        if (isnan(raw) || (isinf(raw) && raw > 0.0f)) {
            local_nonfinite = 1u;
        }
        if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
            if (!isfinite(raw)) {
                local_nonfinite = 1u;
            } else {
                const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
                if (!isfinite(z)) {
                    local_nonfinite = 1u;
                } else {
                    local_max = max(local_max, z);
                    ++local_allowed;
                }
            }
        }
    }

    // Reduce max_logit, allowed_count, nonfinite across 256 threads
    tg_f[tid] = local_max;
    tg_u[tid] = local_allowed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Nonfinite check via atomic OR into tg_hist[0]
    if (tid == 0u) {
        atomic_store_explicit(&tg_hist[0], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_nonfinite != 0u) {
        atomic_fetch_or_explicit(&tg_hist[0], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&tg_hist[0], memory_order_relaxed) != 0u) {
        if (tid == 0u) {
            out_tokens[b] = -1;
            out_errors[b] = GRAIN_SAMPLE_ERR_NONFINITE_LOGIT;
        }
        return;
    }

    // Deterministic tree reduction for max_logit & total_allowed
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            tg_f[tid] = max(tg_f[tid], tg_f[tid + stride]);
            tg_u[tid] += tg_u[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float max_logit = tg_f[0];
    const uint total_allowed = tg_u[0];

    if (total_allowed == 0u || !isfinite(max_logit)) {
        if (tid == 0u) {
            out_tokens[b] = -1;
            out_errors[b] = GRAIN_SAMPLE_ERR_ZERO_MASS;
        }
        return;
    }

    // -----------------------------------------------------------------------
    // Step 2: Min-p threshold in logit space (`z >= max_logit + log(min_p)`)
    // -----------------------------------------------------------------------
    const float min_p_thresh = (cfg.min_p > 0.0f) ? (max_logit + log(cfg.min_p)) : -INFINITY;
    const uint min_p_u = (cfg.min_p > 0.0f) ? grain_f32_to_ordered(min_p_thresh) : 0u;

    // Count tokens passing grammar + min_p
    uint local_minp_cnt = 0u;
    for (uint v = v_start; v < v_end; ++v) {
        if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
            const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
            if (grain_f32_to_ordered(z) >= min_p_u) {
                ++local_minp_cnt;
            }
        }
    }
    tg_u[tid] = local_minp_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) tg_u[tid] += tg_u[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint post_minp_cnt = tg_u[0];

    // -----------------------------------------------------------------------
    // Step 3: Exact Top-K threshold via 4-pass radix select (when 0 < top_k < post_minp_cnt)
    // -----------------------------------------------------------------------
    uint active_thresh_u = min_p_u;
    uint tie_limit_id = V; // If top_k splits ties at active_thresh_u, keep ties with v < tie_limit_id
    bool has_tie_cap = false;
    uint max_ties_at_thresh = 0u;

    if (cfg.top_k > 0u && cfg.top_k < post_minp_cnt) {
        uint prefix = 0u;
        uint rem_k = cfg.top_k;
        for (int shift = 24; shift >= 0; shift -= 8) {
            atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint mask_hi = (shift == 24) ? 0u : (~0u << uint(shift + 8));
            for (uint v = v_start; v < v_end; ++v) {
                if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                    const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
                    const uint u = grain_f32_to_ordered(z);
                    if (u >= min_p_u && ((u & mask_hi) == prefix)) {
                        const uint bin = (u >> uint(shift)) & 0xFFu;
                        atomic_fetch_add_explicit(&tg_hist[bin], 1u, memory_order_relaxed);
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
        active_thresh_u = prefix;
        has_tie_cap = true;
        max_ties_at_thresh = rem_k; // exact number of tied tokens at active_thresh_u to keep (ascending id)
    }

    // If top_k capped ties at active_thresh_u, find exact token-ID cutoff `tie_limit_id`
    if (has_tie_cap) {
        uint local_ties = 0u;
        for (uint v = v_start; v < v_end; ++v) {
            if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
                if (grain_f32_to_ordered(z) == active_thresh_u) {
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
                if (running + c >= max_ties_at_thresh) {
                    target_tid = t;
                    rem_in_tid = max_ties_at_thresh - running;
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
                if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                    const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
                    if (grain_f32_to_ordered(z) == active_thresh_u) {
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
        tie_limit_id = tg_u[2];
    }

    // -----------------------------------------------------------------------
    // Step 4: Exact Top-P (nucleus) filter when top_p < 1.0f
    // -----------------------------------------------------------------------
    if (cfg.top_p < 1.0f) {
        // Total probability mass over current active set (after min_p & top_k)
        float local_sum = 0.0f;
        for (uint v = v_start; v < v_end; ++v) {
            if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
                const uint u = grain_f32_to_ordered(z);
                if (u > active_thresh_u || (u == active_thresh_u && v < tie_limit_id)) {
                    local_sum += exp(z - max_logit);
                }
            }
        }
        tg_f[tid] = local_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) tg_f[tid] += tg_f[tid + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float pre_topp_Z = tg_f[0];
        const float target_mass = cfg.top_p * pre_topp_Z;

        // Binary search in ordered uint32 space [active_thresh_u .. max_u] for smallest threshold
        // tau_p where mass(u >= tau_p) >= target_mass and mass(u > tau_p) < target_mass.
        uint lo_u = active_thresh_u;
        uint hi_u = grain_f32_to_ordered(max_logit);
        for (int it = 0; it < 32 && lo_u < hi_u; ++it) {
            const uint mid_u = lo_u + ((hi_u - lo_u + 1u) >> 1u);
            float local_ge = 0.0f;
            for (uint v = v_start; v < v_end; ++v) {
                if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                    const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
                    const uint u = grain_f32_to_ordered(z);
                    const bool in_set = (u > active_thresh_u) || (u == active_thresh_u && v < tie_limit_id);
                    if (in_set && u >= mid_u) {
                        local_ge += exp(z - max_logit);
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
        }
        // If top_p raised the threshold strictly above active_thresh_u, update active_thresh_u
        // and include boundary ties up to exact nucleus mass >= target_mass!
        if (lo_u > active_thresh_u) {
            active_thresh_u = lo_u;
            // Compute mass strictly above lo_u
            float local_gt = 0.0f;
            for (uint v = v_start; v < v_end; ++v) {
                if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                    const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
                    if (grain_f32_to_ordered(z) > active_thresh_u) {
                        local_gt += exp(z - max_logit);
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
            const float tie_val = exp(grain_ordered_to_f32(active_thresh_u) - max_logit);
            const float rem_mass = max(0.0f, target_mass - gt_mass);
            const uint need_ties = (tie_val > 0.0f) ? max(1u, uint(ceil(rem_mass / tie_val))) : 1u;

            uint local_ties = 0u;
            for (uint v = v_start; v < v_end; ++v) {
                if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                    const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
                    if (grain_f32_to_ordered(z) == active_thresh_u) {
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
                    if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                        const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
                        if (grain_f32_to_ordered(z) == active_thresh_u) {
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
            tie_limit_id = tg_u[2];
        }
    }

    // -----------------------------------------------------------------------
    // Step 5: Exact final probability mass & deterministic ascending-ID CDF draw
    // -----------------------------------------------------------------------
    float local_mass = 0.0f;
    for (uint v = v_start; v < v_end; ++v) {
        if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
            const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
            const uint u = grain_f32_to_ordered(z);
            if (u > active_thresh_u || (u == active_thresh_u && v < tie_limit_id)) {
                local_mass += exp(z - max_logit);
            }
        }
    }
    tg_f[tid] = local_mass;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exclusive prefix sum across 256 contiguous blocks + Philox-4x32-10 draw on thread 0
    if (tid == 0u) {
        float running = 0.0f;
        uint last_nonzero_tid = 256u;
        for (uint t = 0u; t < 256u; ++t) {
            const float m = tg_f[t];
            if (m > 0.0f) {
                last_nonzero_tid = t;
            }
            tg_f[t] = running;
            running += m;
        }
        const float Z_final = running;
        if (!(Z_final > 0.0f) || !isfinite(Z_final) || last_nonzero_tid == 256u) {
            tg_u[0] = GRAIN_SAMPLE_ERR_ZERO_MASS;
            tg_u[1] = 256u;
        } else {
            const ulong seed = rng_seeds[cfg.slot_id];
            const ulong ctr = rng_counters[cfg.slot_id];
            const float u_draw = grain_philox4x32_10_uniform(seed, ctr);
            const float target = u_draw * Z_final;

            uint chosen_tid = last_nonzero_tid;
            for (uint t = 0u; t < 256u; ++t) {
                const float end_t = (t + 1u < 256u) ? tg_f[t + 1u] : Z_final;
                if (target < end_t && end_t > tg_f[t]) {
                    chosen_tid = t;
                    break;
                }
            }
            tg_u[0] = GRAIN_SAMPLE_OK;
            tg_u[1] = chosen_tid;
            tg_f[0] = target - tg_f[chosen_tid]; // residual target inside chosen_tid's contiguous block
            rng_counters[cfg.slot_id] = ctr + 1ull;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_u[0] != GRAIN_SAMPLE_OK) {
        if (tid == 0u) {
            out_tokens[b] = -1;
            out_errors[b] = tg_u[0];
        }
        return;
    }

    if (tid == tg_u[1]) {
        const float rem_target = tg_f[0];
        float cdf = 0.0f;
        int picked = -1;
        for (uint v = v_start; v < v_end; ++v) {
            if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
                const uint u = grain_f32_to_ordered(z);
                if (u > active_thresh_u || (u == active_thresh_u && v < tie_limit_id)) {
                    const float prob = exp(z - max_logit);
                    if (prob > 0.0f) {
                        picked = int(v);
                        cdf += prob;
                        if (cdf > rem_target) {
                            break;
                        }
                    }
                }
            }
        }
        out_tokens[b] = picked;
        out_errors[b] = (picked >= 0) ? GRAIN_SAMPLE_OK : GRAIN_SAMPLE_ERR_ZERO_MASS;
    }
    (void)simd_id;
    (void)lane;
}
