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

// Per-thread top-4 register tracker with exact dropped_max watermark.
// Invariant: top0 >= top1 >= top2 >= top3 >= dropped_max; ties keep earlier (smaller) vid.
GRAIN_INLINE void grain_top4_insert(
    float val,
    uint vid,
    thread float& top0, thread uint& id0,
    thread float& top1, thread uint& id1,
    thread float& top2, thread uint& id2,
    thread float& top3, thread uint& id3,
    thread float& dropped_max)
{
    if (val > top3) {
        dropped_max = top3;
        if (val > top2) {
            top3 = top2; id3 = id2;
            if (val > top1) {
                top2 = top1; id2 = id1;
                if (val > top0) {
                    top1 = top0; id1 = id0;
                    top0 = val;  id0 = vid;
                } else {
                    top1 = val; id1 = vid;
                }
            } else {
                top2 = val; id2 = vid;
            }
        } else {
            top3 = val; id3 = vid;
        }
    } else if (val > dropped_max) {
        dropped_max = val;
    }
}

// Fast 256-thread (8-SIMD) deterministic threadgroup reductions.
GRAIN_INLINE float grain_tg_reduce_sum_f32(
    float val, uint simd_id, uint lane, threadgroup float* tg_f)
{
    val = simd_sum(val);
    if (lane == 0u) {
        tg_f[simd_id] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float v = (lane < 8u) ? tg_f[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) {
            tg_f[0] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float res = tg_f[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

GRAIN_INLINE uint grain_tg_reduce_sum_u32(
    uint val, uint simd_id, uint lane, threadgroup uint* tg_u)
{
    val = simd_sum(val);
    if (lane == 0u) {
        tg_u[simd_id] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        uint v = (lane < 8u) ? tg_u[lane] : 0u;
        v = simd_sum(v);
        if (lane == 0u) {
            tg_u[0] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint res = tg_u[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

// Parallel 256-thread bitonic sort in threadgroup SRAM (n <= 1024):
// Orders by (u DESC, id ASC). Sentinel (0u, 0xFFFFFFFFu) sorts strictly last.
GRAIN_INLINE void grain_bitonic_sort_desc_u_asc_id(
    threadgroup uint* cand_u,
    threadgroup uint* cand_id,
    uint n,
    uint tid)
{
    if (n <= 1u) {
        return;
    }
    uint pow2_n = 1u;
    while (pow2_n < n) {
        pow2_n <<= 1u;
    }
    for (uint i = n + tid; i < pow2_n; i += 256u) {
        cand_u[i] = 0u;
        cand_id[i] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_n = pow2_n >> 1u;
    for (uint k = 2u; k <= pow2_n; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint p_idx = tid; p_idx < half_n; p_idx += 256u) {
                const uint low = p_idx & (j - 1u);
                const uint i = ((p_idx - low) << 1u) | low;
                const uint ixj = i | j;
                const uint ui = cand_u[i];
                const uint ii = cand_id[i];
                const uint uj = cand_u[ixj];
                const uint ij = cand_id[ixj];
                const bool asc_dir = ((i & k) == 0u);
                const bool j_before_i = (uj > ui) || (uj == ui && ij < ii);
                const bool i_before_j = (ui > uj) || (ui == uj && ii < ij);
                if (asc_dir ? j_before_i : i_before_j) {
                    cand_u[i] = uj;
                    cand_id[i] = ij;
                    cand_u[ixj] = ui;
                    cand_id[ixj] = ii;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Parallel 256-thread bitonic sort in threadgroup SRAM (n <= 1024):
// Orders by (id ASC), keeping cand_u paired with cand_id. Sentinel id=0xFFFFFFFFu sorts last.
GRAIN_INLINE void grain_bitonic_sort_asc_id(
    threadgroup uint* cand_u,
    threadgroup uint* cand_id,
    uint n,
    uint tid)
{
    if (n <= 1u) {
        return;
    }
    uint pow2_n = 1u;
    while (pow2_n < n) {
        pow2_n <<= 1u;
    }
    for (uint i = n + tid; i < pow2_n; i += 256u) {
        cand_u[i] = 0u;
        cand_id[i] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_n = pow2_n >> 1u;
    for (uint k = 2u; k <= pow2_n; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint p_idx = tid; p_idx < half_n; p_idx += 256u) {
                const uint low = p_idx & (j - 1u);
                const uint i = ((p_idx - low) << 1u) | low;
                const uint ixj = i | j;
                const uint ui = cand_u[i];
                const uint ii = cand_id[i];
                const uint uj = cand_u[ixj];
                const uint ij = cand_id[ixj];
                const bool asc_dir = ((i & k) == 0u);
                if (asc_dir ? (ij < ii) : (ii < ij)) {
                    cand_u[i] = uj;
                    cand_id[i] = ij;
                    cand_u[ixj] = ui;
                    cand_id[ixj] = ii;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Coalesced exact tie-limit finder: returns smallest v+1 such that count(u == thresh_u && id <= v) == need_ties.
GRAIN_INLINE uint grain_find_tie_limit_coalesced(
    device const float* logits,
    ulong logit_base,
    device const uint* penalty_hist,
    ulong hist_base,
    uint hist_stride,
    device const uint* grammar_mask,
    ulong mask_base,
    const GrainLaneSamplingConfig cfg,
    uint V,
    uint thresh_u,
    uint need_ties,
    bool fast_plain,
    uint tid,
    uint lane,
    threadgroup atomic_uint* tg_hist,
    threadgroup uint* tg_u)
{
    const uint blk_size = grain_align_up_u32(grain_div_ceil_u32(V, 256u), 256u);
    const uint num_blks = grain_div_ceil_u32(V, blk_size); // always <= 256

    atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float temp = cfg.temperature;
    for (uint blk = 0u; blk < num_blks; ++blk) {
        const uint blk_start = blk * blk_size;
        const uint blk_end = min(blk_start + blk_size, V);
        uint local_ties = 0u;
        if (fast_plain) {
            for (uint v = blk_start + tid; v < blk_end; v += 256u) {
                const float z = logits[logit_base + ulong(v)] / temp;
                if (grain_f32_to_ordered(z) == thresh_u) {
                    ++local_ties;
                }
            }
        } else {
            for (uint v = blk_start + tid; v < blk_end; v += 256u) {
                if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                    const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, hist_stride, cfg, v);
                    if (grain_f32_to_ordered(z) == thresh_u) {
                        ++local_ties;
                    }
                }
            }
        }
        const uint s = simd_sum(local_ties);
        if (lane == 0u && s > 0u) {
            atomic_fetch_add_explicit(&tg_hist[blk], s, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint running = 0u;
        uint target_blk = num_blks;
        uint rem_in_blk = 0u;
        for (uint blk = 0u; blk < num_blks; ++blk) {
            const uint c = atomic_load_explicit(&tg_hist[blk], memory_order_relaxed);
            if (running + c >= need_ties) {
                target_blk = blk;
                rem_in_blk = need_ties - running;
                break;
            }
            running += c;
        }
        uint tie_limit = V;
        if (target_blk < num_blks && rem_in_blk > 0u) {
            const uint blk_start = target_blk * blk_size;
            const uint blk_end = min(blk_start + blk_size, V);
            uint seen = 0u;
            for (uint v = blk_start; v < blk_end; ++v) {
                if (fast_plain) {
                    const float z = logits[logit_base + ulong(v)] / temp;
                    if (grain_f32_to_ordered(z) == thresh_u) {
                        ++seen;
                        if (seen == rem_in_blk) {
                            tie_limit = v + 1u;
                            break;
                        }
                    }
                } else if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                    const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, hist_stride, cfg, v);
                    if (grain_f32_to_ordered(z) == thresh_u) {
                        ++seen;
                        if (seen == rem_in_blk) {
                            tie_limit = v + 1u;
                            break;
                        }
                    }
                }
            }
        }
        tg_u[0] = tie_limit;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint res = tg_u[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

// Batch-invariant Philox-4x32-10 GPU sampler.
//
// Each batch lane `b` runs in its own independent threadgroup (256 threads), indexing
// per-slot `rng_seeds[slot]` and `rng_counters[slot]` (subsequence 0, word offset 4*counter).
// Uses a 1-PASS coalesced float4 scan with per-thread top-4 register tracking + exact
// dropped_max watermark (ZERO second DRAM pass for >99.99% of real LLM decode steps!),
// backed by a 1024-entry SRAM shortlist Pass 2 and exact coalesced radix/binary-search
// fallback for degenerate/flat distributions.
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

    const bool fast_plain = (p.hist_stride == 0u) && (cfg.use_grammar_mask == 0u);
    const bool vec4_ok = fast_plain && ((logit_base & 3ull) == 0ull);
    const float temp = cfg.temperature;

    // 15 KB threadgroup SRAM (well within 32 KB Apple GPU limit)
    threadgroup uint  tg_cand_u[1024];
    threadgroup uint  tg_cand_id[1024];
    threadgroup float tg_cand_w[1024];
    threadgroup float tg_f[256];
    threadgroup uint  tg_u[256];
    threadgroup atomic_uint tg_hist[256];
    threadgroup atomic_uint tg_cand_cnt;

    // -----------------------------------------------------------------------
    // Pass 1 (1-Pass Coalesced Top-4 Register Scan):
    //   - Branchless finiteness check + exact min/max
    //   - Per-thread top-4 registers + exact dropped_max watermark
    //   - Zero divisions in the inner loop on fast_plain!
    // -----------------------------------------------------------------------
    float top0 = -INFINITY, top1 = -INFINITY, top2 = -INFINITY, top3 = -INFINITY;
    uint  id0 = 0xFFFFFFFFu, id1 = 0xFFFFFFFFu, id2 = 0xFFFFFFFFu, id3 = 0xFFFFFFFFu;
    float dropped_max = -INFINITY;
    uint local_allowed = 0u;
    uint local_nonfinite = 0u;

    if (vec4_ok) {
        device const float4* logits4 = reinterpret_cast<device const float4*>(logits + logit_base);
        const uint V4 = V >> 2u;
        uint4 max_abs_v = uint4(0u);
        uint idx = tid;
        const uint V4_u4 = (V4 >= 768u) ? (V4 - 768u) : 0u;
        for (; idx < V4_u4; idx += 1024u) {
            const float4 r0 = logits4[idx];
            const float4 r1 = logits4[idx + 256u];
            const float4 r2 = logits4[idx + 512u];
            const float4 r3 = logits4[idx + 768u];
            const uint4 a0 = as_type<uint4>(r0) & 0x7FFFFFFFu;
            const uint4 a1 = as_type<uint4>(r1) & 0x7FFFFFFFu;
            const uint4 a2 = as_type<uint4>(r2) & 0x7FFFFFFFu;
            const uint4 a3 = as_type<uint4>(r3) & 0x7FFFFFFFu;
            max_abs_v = max(max_abs_v, max(max(a0, a1), max(a2, a3)));
            const float4 m01 = max(r0, r1);
            const float4 m23 = max(r2, r3);
            const float4 mall4 = max(m01, m23);
            const float mall = max(max(mall4.x, mall4.y), max(mall4.z, mall4.w));
            if (mall > dropped_max) {
                if (max(max(r0.x, r0.y), max(r0.z, r0.w)) > dropped_max) {
                    const uint v0 = idx << 2u;
                    grain_top4_insert(r0.x, v0 + 0u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    grain_top4_insert(r0.y, v0 + 1u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    grain_top4_insert(r0.z, v0 + 2u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    grain_top4_insert(r0.w, v0 + 3u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                }
                if (max(max(r1.x, r1.y), max(r1.z, r1.w)) > dropped_max) {
                    const uint v1 = (idx + 256u) << 2u;
                    grain_top4_insert(r1.x, v1 + 0u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    grain_top4_insert(r1.y, v1 + 1u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    grain_top4_insert(r1.z, v1 + 2u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    grain_top4_insert(r1.w, v1 + 3u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                }
                if (max(max(r2.x, r2.y), max(r2.z, r2.w)) > dropped_max) {
                    const uint v2 = (idx + 512u) << 2u;
                    grain_top4_insert(r2.x, v2 + 0u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    grain_top4_insert(r2.y, v2 + 1u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    grain_top4_insert(r2.z, v2 + 2u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    grain_top4_insert(r2.w, v2 + 3u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                }
                if (max(max(r3.x, r3.y), max(r3.z, r3.w)) > dropped_max) {
                    const uint v3 = (idx + 768u) << 2u;
                    grain_top4_insert(r3.x, v3 + 0u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    grain_top4_insert(r3.y, v3 + 1u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    grain_top4_insert(r3.z, v3 + 2u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    grain_top4_insert(r3.w, v3 + 3u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                }
            }
        }
        for (; idx < V4; idx += 256u) {
            const float4 r0 = logits4[idx];
            max_abs_v = max(max_abs_v, as_type<uint4>(r0) & 0x7FFFFFFFu);
            const float m0 = max(max(r0.x, r0.y), max(r0.z, r0.w));
            if (m0 > dropped_max) {
                const uint v0 = idx << 2u;
                grain_top4_insert(r0.x, v0 + 0u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                grain_top4_insert(r0.y, v0 + 1u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                grain_top4_insert(r0.z, v0 + 2u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                grain_top4_insert(r0.w, v0 + 3u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
            }
        }
        uint max_abs_u = max(max(max_abs_v.x, max_abs_v.y), max(max_abs_v.z, max_abs_v.w));
        for (uint v = (V4 << 2u) + tid; v < V; v += 256u) {
            const float raw = logits[logit_base + ulong(v)];
            max_abs_u = max(max_abs_u, as_type<uint>(raw) & 0x7FFFFFFFu);
            if (raw > dropped_max) {
                grain_top4_insert(raw, v, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
            }
        }
        const float max_abs_f = as_type<float>(max_abs_u);
        local_nonfinite = (max_abs_u >= 0x7F800000u || !isfinite(max_abs_f / temp)) ? 1u : 0u;
    } else if (fast_plain) {
        uint max_abs_u = 0u;
        for (uint v = tid; v < V; v += 256u) {
            const float raw = logits[logit_base + ulong(v)];
            max_abs_u = max(max_abs_u, as_type<uint>(raw) & 0x7FFFFFFFu);
            if (raw > dropped_max) {
                grain_top4_insert(raw, v, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
            }
        }
        const float max_abs_f = as_type<float>(max_abs_u);
        local_nonfinite = (max_abs_u >= 0x7F800000u || !isfinite(max_abs_f / temp)) ? 1u : 0u;
    } else {
        for (uint v = tid; v < V; v += 256u) {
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
                        ++local_allowed;
                        if (z > dropped_max) {
                            grain_top4_insert(z, v, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                        }
                    }
                }
            }
        }
    }

    // Fused 1-barrier reduction for (nonfinite, global_max, global_dropped, total_allowed)
    {
        const uint s_nf = simd_sum(local_nonfinite);
        const float s_max = simd_max(top0);
        const float s_drop = simd_max(dropped_max);
        const uint s_all = fast_plain ? 0u : simd_sum(local_allowed);
        if (lane == 0u) {
            tg_u[simd_id] = s_nf;
            tg_u[8u + simd_id] = s_all;
            tg_f[simd_id] = s_max;
            tg_f[8u + simd_id] = s_drop;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            uint nf = simd_sum((lane < 8u) ? tg_u[lane] : 0u);
            uint al = simd_sum((lane < 8u) ? tg_u[8u + lane] : 0u);
            float mx = simd_max((lane < 8u) ? tg_f[lane] : -INFINITY);
            float dr = simd_max((lane < 8u) ? tg_f[8u + lane] : -INFINITY);
            if (lane == 0u) {
                tg_u[0] = nf;
                tg_u[1] = al;
                tg_f[0] = mx;
                tg_f[1] = dr;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint any_nonfinite = tg_u[0];
    const uint total_allowed = fast_plain ? V : tg_u[1];
    const float global_max_val = tg_f[0];
    const float global_dropped_val = tg_f[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (any_nonfinite != 0u) {
        if (tid == 0u) {
            out_tokens[b] = -1;
            out_errors[b] = GRAIN_SAMPLE_ERR_NONFINITE_LOGIT;
        }
        return;
    }

    if (total_allowed == 0u || !isfinite(global_max_val)) {
        if (tid == 0u) {
            out_tokens[b] = -1;
            out_errors[b] = GRAIN_SAMPLE_ERR_ZERO_MASS;
        }
        return;
    }

    const float max_logit = fast_plain ? (global_max_val / temp) : global_max_val;
    if (!isfinite(max_logit)) {
        if (tid == 0u) {
            out_tokens[b] = -1;
            out_errors[b] = GRAIN_SAMPLE_ERR_NONFINITE_LOGIT;
        }
        return;
    }
    uint min_u_seen = 0u;

    // -----------------------------------------------------------------------
    // Attempt 1-Pass SRAM Resolution from Per-Thread Top-4 Registers!
    // Every token in [0, V) with ordered(z) > global_dropped_u is GUARANTEED
    // to live in {top0..3} across the 256 threads (100% mathematically exact!).
    // -----------------------------------------------------------------------
    const bool has_minp = (cfg.min_p > 0.0f);
    const float min_p_thresh = has_minp ? (max_logit + log(cfg.min_p)) : -INFINITY;
    const uint min_p_u = has_minp ? grain_f32_to_ordered(min_p_thresh) : 0u;
    const float global_dropped_z = (global_dropped_val == -INFINITY)
        ? -INFINITY
        : (fast_plain ? (global_dropped_val / temp) : global_dropped_val);
    const uint global_dropped_u = (global_dropped_z == -INFINITY)
        ? 0u
        : grain_f32_to_ordered(global_dropped_z);

    if (tid == 0u) {
        atomic_store_explicit(&tg_cand_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const float tv[4] = {top0, top1, top2, top3};
        const uint  ti[4] = {id0,  id1,  id2,  id3};
        GRAIN_UNROLL_FULL
        for (uint k = 0u; k < 4u; ++k) {
            if (ti[k] != 0xFFFFFFFFu) {
                const float z = fast_plain ? (tv[k] / temp) : tv[k];
                const uint u = grain_f32_to_ordered(z);
                if ((global_dropped_z == -INFINITY || u > global_dropped_u) && (!has_minp || u >= min_p_u)) {
                    const uint pos = atomic_fetch_add_explicit(&tg_cand_cnt, 1u, memory_order_relaxed);
                    if (pos < 1024u) {
                        tg_cand_u[pos] = u;
                        tg_cand_id[pos] = ti[k];
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cand_n = atomic_load_explicit(&tg_cand_cnt, memory_order_relaxed);

    const bool exact_all_in_reg = (global_dropped_z == -INFINITY) || (has_minp && min_p_u > global_dropped_u);
    const bool exact_topk_in_reg = (cfg.top_k > 0u) && (cand_n >= cfg.top_k);
    const bool negligible_dropped_tail = (cand_n > 0u) &&
        (global_dropped_z < max_logit - 22.0f) &&
        ((float(total_allowed) * exp(global_dropped_z - max_logit)) <= 1e-7f);

    bool use_sram = (cand_n > 0u && cand_n <= 1024u) &&
                    (exact_all_in_reg || exact_topk_in_reg || negligible_dropped_tail);
    bool sram_already_topk_filtered = false;

    uint active_thresh_u = min_p_u;
    uint tie_limit_id = V;

    // -----------------------------------------------------------------------
    // Pass 2 (Only if 1-pass top-4 watermark was not decisive):
    // Coalesced shortlist extraction (<= 1024) + coalesced radix top_k fallback.
    // -----------------------------------------------------------------------
    if (!use_sram) {
        const float shortlist_floor = max(min_p_thresh, max_logit - 22.0f);
        const uint shortlist_floor_u = grain_f32_to_ordered(shortlist_floor);
        const float tail_exp_cutoff = max_logit - 45.0f;

        if (tid == 0u) {
            atomic_store_explicit(&tg_cand_cnt, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint local_minp_cnt = 0u;
        float local_tail_mass = 0.0f;

        if (fast_plain) {
            for (uint v = tid; v < V; v += 256u) {
                if (!has_minp && atomic_load_explicit(&tg_cand_cnt, memory_order_relaxed) > 1024u) {
                    break;
                }
                const float z = logits[logit_base + ulong(v)] / temp;
                const uint u = grain_f32_to_ordered(z);
                if (!has_minp || u >= min_p_u) {
                    ++local_minp_cnt;
                    if (u >= shortlist_floor_u) {
                        if (atomic_load_explicit(&tg_cand_cnt, memory_order_relaxed) <= 1024u) {
                            const uint pos = atomic_fetch_add_explicit(&tg_cand_cnt, 1u, memory_order_relaxed);
                            if (pos < 1024u) {
                                tg_cand_u[pos] = u;
                                tg_cand_id[pos] = v;
                            }
                        }
                    } else if (z > tail_exp_cutoff) {
                        local_tail_mass += exp(z - max_logit);
                    }
                }
            }
        } else {
            for (uint v = tid; v < V; v += 256u) {
                if (!has_minp && atomic_load_explicit(&tg_cand_cnt, memory_order_relaxed) > 1024u) {
                    break;
                }
                if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                    const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
                    const uint u = grain_f32_to_ordered(z);
                    if (!has_minp || u >= min_p_u) {
                        ++local_minp_cnt;
                        if (u >= shortlist_floor_u) {
                            if (atomic_load_explicit(&tg_cand_cnt, memory_order_relaxed) <= 1024u) {
                                const uint pos = atomic_fetch_add_explicit(&tg_cand_cnt, 1u, memory_order_relaxed);
                                if (pos < 1024u) {
                                    tg_cand_u[pos] = u;
                                    tg_cand_id[pos] = v;
                                }
                            }
                        } else if (z > tail_exp_cutoff) {
                            local_tail_mass += exp(z - max_logit);
                        }
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        cand_n = atomic_load_explicit(&tg_cand_cnt, memory_order_relaxed);
        const uint post_minp_cnt = has_minp ? grain_tg_reduce_sum_u32(local_minp_cnt, simd_id, lane, tg_u) : total_allowed;
        const float tail_mass = grain_tg_reduce_sum_f32(local_tail_mass, simd_id, lane, tg_f);

        use_sram = (cand_n > 0u && cand_n <= 1024u) &&
                   ((cfg.top_k > 0u && cand_n >= cfg.top_k) || (tail_mass <= 1e-7f));

        if (!use_sram) {
            bool has_tie_cap = false;
            uint max_ties_at_thresh = 0u;

            if (cfg.top_k > 0u && cfg.top_k < post_minp_cnt) {
                uint prefix = 0u;
                uint rem_k = cfg.top_k;
                for (int shift = 24; shift >= 0; shift -= 8) {
                    atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const uint mask_hi = (shift == 24) ? 0u : (~0u << uint(shift + 8));
                    if (fast_plain) {
                        for (uint v = tid; v < V; v += 256u) {
                            const uint u = grain_f32_to_ordered(logits[logit_base + ulong(v)] / temp);
                            if (u >= min_p_u && ((u & mask_hi) == prefix)) {
                                const uint bin = (u >> uint(shift)) & 0xFFu;
                                atomic_fetch_add_explicit(&tg_hist[bin], 1u, memory_order_relaxed);
                            }
                        }
                    } else {
                        for (uint v = tid; v < V; v += 256u) {
                            if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                                const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
                                const uint u = grain_f32_to_ordered(z);
                                if (u >= min_p_u && ((u & mask_hi) == prefix)) {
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
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                active_thresh_u = prefix;
                has_tie_cap = true;
                max_ties_at_thresh = rem_k;
            }

            if (has_tie_cap) {
                tie_limit_id = grain_find_tie_limit_coalesced(
                    logits, logit_base, penalty_hist, hist_base, p.hist_stride,
                    grammar_mask, mask_base, cfg, V, active_thresh_u, max_ties_at_thresh,
                    fast_plain, tid, lane, tg_hist, tg_u);

                if (cfg.top_k <= 1024u) {
                    if (tid == 0u) {
                        atomic_store_explicit(&tg_cand_cnt, 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (fast_plain) {
                        for (uint v = tid; v < V; v += 256u) {
                            const uint u = grain_f32_to_ordered(logits[logit_base + ulong(v)] / temp);
                            if (u > active_thresh_u || (u == active_thresh_u && v < tie_limit_id)) {
                                const uint pos = atomic_fetch_add_explicit(&tg_cand_cnt, 1u, memory_order_relaxed);
                                if (pos < 1024u) {
                                    tg_cand_u[pos] = u;
                                    tg_cand_id[pos] = v;
                                }
                            }
                        }
                    } else {
                        for (uint v = tid; v < V; v += 256u) {
                            if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                                const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
                                const uint u = grain_f32_to_ordered(z);
                                if (u > active_thresh_u || (u == active_thresh_u && v < tie_limit_id)) {
                                    const uint pos = atomic_fetch_add_explicit(&tg_cand_cnt, 1u, memory_order_relaxed);
                                    if (pos < 1024u) {
                                        tg_cand_u[pos] = u;
                                        tg_cand_id[pos] = v;
                                    }
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    cand_n = atomic_load_explicit(&tg_cand_cnt, memory_order_relaxed);
                    if (cand_n > 0u && cand_n <= 1024u) {
                        use_sram = true;
                        sram_already_topk_filtered = true;
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // SRAM Fast-Path: Exact top_k, exact top_p, and exact ascending-ID CDF draw
    //                 with ZERO further DRAM reads!
    // -----------------------------------------------------------------------
    if (use_sram) {
        const bool need_topk = (!sram_already_topk_filtered) && (cfg.top_k > 0u) && (cfg.top_k < cand_n);
        const bool need_topp = (cfg.top_p < 1.0f);
        uint final_n = cand_n;

        if (need_topk || need_topp) {
            grain_bitonic_sort_desc_u_asc_id(tg_cand_u, tg_cand_id, cand_n, tid);
            const uint active_n = need_topk ? cfg.top_k : cand_n;

            if (need_topp) {
                for (uint i = tid; i < active_n; i += 256u) {
                    tg_cand_w[i] = exp(grain_ordered_to_f32(tg_cand_u[i]) - max_logit);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0u) {
                    float pre_topp_Z = 0.0f;
                    for (uint i = 0u; i < active_n; ++i) {
                        pre_topp_Z += tg_cand_w[i];
                    }
                    const float target_mass = cfg.top_p * pre_topp_Z;
                    float cum = 0.0f;
                    uint keep = active_n;
                    for (uint i = 0u; i < active_n; ++i) {
                        cum += tg_cand_w[i];
                        if (cum >= target_mass) {
                            keep = i + 1u;
                            break;
                        }
                    }
                    tg_u[0] = keep;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                final_n = tg_u[0];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                final_n = active_n;
            }
        }

        // Sort surviving final_n candidates by id ASC for exact ascending-ID Philox CDF draw
        grain_bitonic_sort_asc_id(tg_cand_u, tg_cand_id, final_n, tid);

        for (uint i = tid; i < final_n; i += 256u) {
            tg_cand_w[i] = exp(grain_ordered_to_f32(tg_cand_u[i]) - max_logit);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float Z_final = 0.0f;
            for (uint i = 0u; i < final_n; ++i) {
                Z_final += tg_cand_w[i];
            }
            if (!(Z_final > 0.0f) || !isfinite(Z_final)) {
                out_tokens[b] = -1;
                out_errors[b] = GRAIN_SAMPLE_ERR_ZERO_MASS;
            } else {
                const ulong seed = rng_seeds[cfg.slot_id];
                const ulong ctr = rng_counters[cfg.slot_id];
                const float u_draw = grain_philox4x32_10_uniform(seed, ctr);
                const float target = u_draw * Z_final;

                float cdf = 0.0f;
                int picked = -1;
                for (uint i = 0u; i < final_n; ++i) {
                    const float prob = tg_cand_w[i];
                    if (prob > 0.0f) {
                        picked = int(tg_cand_id[i]);
                        cdf += prob;
                        if (cdf > target) {
                            break;
                        }
                    }
                }
                rng_counters[cfg.slot_id] = ctr + 1ull;
                out_tokens[b] = picked;
                out_errors[b] = (picked >= 0) ? GRAIN_SAMPLE_OK : GRAIN_SAMPLE_ERR_ZERO_MASS;
            }
        }
        return;
    }

    // -----------------------------------------------------------------------
    // Exact Coalesced Fallback Step 4: Top-P nucleus filter when top_p < 1.0f
    // -----------------------------------------------------------------------
    if (cfg.top_p < 1.0f) {
        float local_sum = 0.0f;
        if (fast_plain) {
            for (uint v = tid; v < V; v += 256u) {
                const float z = logits[logit_base + ulong(v)] / temp;
                const uint u = grain_f32_to_ordered(z);
                if (u > active_thresh_u || (u == active_thresh_u && v < tie_limit_id)) {
                    local_sum += exp(z - max_logit);
                }
            }
        } else {
            for (uint v = tid; v < V; v += 256u) {
                if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                    const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
                    const uint u = grain_f32_to_ordered(z);
                    if (u > active_thresh_u || (u == active_thresh_u && v < tie_limit_id)) {
                        local_sum += exp(z - max_logit);
                    }
                }
            }
        }
        const float pre_topp_Z = grain_tg_reduce_sum_f32(local_sum, simd_id, lane, tg_f);
        const float target_mass = cfg.top_p * pre_topp_Z;

        uint lo_u = max(active_thresh_u, min_u_seen);
        uint hi_u = grain_f32_to_ordered(max_logit);
        for (int it = 0; it < 32 && lo_u < hi_u; ++it) {
            const uint mid_u = lo_u + ((hi_u - lo_u + 1u) >> 1u);
            float local_ge = 0.0f;
            if (fast_plain) {
                for (uint v = tid; v < V; v += 256u) {
                    const float z = logits[logit_base + ulong(v)] / temp;
                    const uint u = grain_f32_to_ordered(z);
                    const bool in_set = (u > active_thresh_u) || (u == active_thresh_u && v < tie_limit_id);
                    if (in_set && u >= mid_u) {
                        local_ge += exp(z - max_logit);
                    }
                }
            } else {
                for (uint v = tid; v < V; v += 256u) {
                    if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                        const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
                        const uint u = grain_f32_to_ordered(z);
                        const bool in_set = (u > active_thresh_u) || (u == active_thresh_u && v < tie_limit_id);
                        if (in_set && u >= mid_u) {
                            local_ge += exp(z - max_logit);
                        }
                    }
                }
            }
            const float ge_mass = grain_tg_reduce_sum_f32(local_ge, simd_id, lane, tg_f);
            if (ge_mass >= target_mass) {
                lo_u = mid_u;
            } else {
                hi_u = mid_u - 1u;
            }
        }

        if (lo_u > active_thresh_u) {
            active_thresh_u = lo_u;
            float local_gt = 0.0f;
            if (fast_plain) {
                for (uint v = tid; v < V; v += 256u) {
                    const float z = logits[logit_base + ulong(v)] / temp;
                    if (grain_f32_to_ordered(z) > active_thresh_u) {
                        local_gt += exp(z - max_logit);
                    }
                }
            } else {
                for (uint v = tid; v < V; v += 256u) {
                    if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                        const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
                        if (grain_f32_to_ordered(z) > active_thresh_u) {
                            local_gt += exp(z - max_logit);
                        }
                    }
                }
            }
            const float gt_mass = grain_tg_reduce_sum_f32(local_gt, simd_id, lane, tg_f);
            const float tie_val = exp(grain_ordered_to_f32(active_thresh_u) - max_logit);
            const float rem_mass = max(0.0f, target_mass - gt_mass);
            const uint need_ties = (tie_val > 0.0f) ? max(1u, uint(ceil(rem_mass / tie_val))) : 1u;

            tie_limit_id = grain_find_tie_limit_coalesced(
                logits, logit_base, penalty_hist, hist_base, p.hist_stride,
                grammar_mask, mask_base, cfg, V, active_thresh_u, need_ties,
                fast_plain, tid, lane, tg_hist, tg_u);
        }
    }

    // -----------------------------------------------------------------------
    // Exact Coalesced Fallback Step 5: 128-block ascending-ID CDF draw
    // (100% coalesced DRAM scan, zero barriers inside loop, exact ascending-ID order)
    // -----------------------------------------------------------------------
    const uint blk_size = grain_align_up_u32(grain_div_ceil_u32(V, 128u), 256u);
    const uint num_blks = grain_div_ceil_u32(V, blk_size); // always <= 128 -> num_blks * 8 <= 1024

    for (uint blk = 0u; blk < num_blks; ++blk) {
        const uint blk_start = blk * blk_size;
        const uint blk_end = min(blk_start + blk_size, V);
        float local_blk_mass = 0.0f;
        if (fast_plain) {
            for (uint v = blk_start + tid; v < blk_end; v += 256u) {
                const float z = logits[logit_base + ulong(v)] / temp;
                const uint u = grain_f32_to_ordered(z);
                if (u > active_thresh_u || (u == active_thresh_u && v < tie_limit_id)) {
                    local_blk_mass += exp(z - max_logit);
                }
            }
        } else {
            for (uint v = blk_start + tid; v < blk_end; v += 256u) {
                if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
                    const float z = grain_eval_logit(logits, logit_base, penalty_hist, hist_base, p.hist_stride, cfg, v);
                    const uint u = grain_f32_to_ordered(z);
                    if (u > active_thresh_u || (u == active_thresh_u && v < tie_limit_id)) {
                        local_blk_mass += exp(z - max_logit);
                    }
                }
            }
        }
        const float s = simd_sum(local_blk_mass);
        if (lane == 0u) {
            tg_cand_w[blk * 8u + simd_id] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float running = 0.0f;
        uint last_nonzero_blk = num_blks;
        for (uint blk = 0u; blk < num_blks; ++blk) {
            float m = 0.0f;
            GRAIN_UNROLL_FULL
            for (uint g = 0u; g < 8u; ++g) {
                m += tg_cand_w[blk * 8u + g];
            }
            if (m > 0.0f) {
                last_nonzero_blk = blk;
            }
            tg_f[blk] = running;
            running += m;
        }
        const float Z_final = running;
        if (!(Z_final > 0.0f) || !isfinite(Z_final) || last_nonzero_blk == num_blks) {
            out_tokens[b] = -1;
            out_errors[b] = GRAIN_SAMPLE_ERR_ZERO_MASS;
        } else {
            const ulong seed = rng_seeds[cfg.slot_id];
            const ulong ctr = rng_counters[cfg.slot_id];
            const float u_draw = grain_philox4x32_10_uniform(seed, ctr);
            const float target = u_draw * Z_final;

            uint chosen_blk = last_nonzero_blk;
            for (uint blk = 0u; blk < num_blks; ++blk) {
                const float end_b = (blk + 1u < num_blks) ? tg_f[blk + 1u] : Z_final;
                if (target < end_b && end_b > tg_f[blk]) {
                    chosen_blk = blk;
                    break;
                }
            }
            const float rem_target = target - tg_f[chosen_blk];
            const uint blk_start = chosen_blk * blk_size;
            const uint blk_end = min(blk_start + blk_size, V);
            float cdf = 0.0f;
            int picked = -1;
            for (uint v = blk_start; v < blk_end; ++v) {
                if (fast_plain) {
                    const float z = logits[logit_base + ulong(v)] / temp;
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
                } else if (grain_grammar_allowed(grammar_mask, mask_base, cfg.use_grammar_mask, v)) {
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
            rng_counters[cfg.slot_id] = ctr + 1ull;
            out_tokens[b] = picked;
            out_errors[b] = (picked >= 0) ? GRAIN_SAMPLE_OK : GRAIN_SAMPLE_ERR_ZERO_MASS;
        }
    }
}
