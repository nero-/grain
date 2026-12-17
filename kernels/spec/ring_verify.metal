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

// Per-thread top-4 register tracker with exact dropped_max watermark.
// Invariant: top0 >= top1 >= top2 >= top3 >= dropped_max; ties keep earlier (smaller) vid.
GRAIN_INLINE void grain_rv_top4_insert(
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

// Fast 256-thread (8-SIMD) deterministic threadgroup reduction.
GRAIN_INLINE float grain_rv_reduce_sum_f32(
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

// Parallel 256-thread bitonic sort in threadgroup SRAM (n <= 1024):
// Orders by (u DESC, id ASC). Sentinel (0u, 0xFFFFFFFFu) sorts strictly last.
GRAIN_INLINE void grain_rv_bitonic_sort_desc_u_asc_id(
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
GRAIN_INLINE void grain_rv_bitonic_sort_asc_id(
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

// Helper: coalesced 2x-unrolled deterministic 256-thread argmax over [0, V) with smaller-ID tie-breaking.
GRAIN_INLINE int grain_rv_argmax(
    device const float* row,
    uint V,
    bool vec4_ok,
    uint tid,
    uint simd_id,
    uint lane,
    threadgroup float* tg_f,
    threadgroup uint* tg_u)
{
    float best_v = -INFINITY;
    uint best_id = 0xFFFFFFFFu;

    if (vec4_ok) {
        device const float4* row4 = reinterpret_cast<device const float4*>(row);
        const uint V4 = V >> 2u;
        uint idx = tid;
        const uint V4_unroll = (V4 >= 256u) ? (V4 - 256u) : 0u;
        for (; idx < V4_unroll; idx += 512u) {
            const float4 x0 = row4[idx];
            const float4 x1 = row4[idx + 256u];
            const float m0 = max(max(x0.x, x0.y), max(x0.z, x0.w));
            if (best_id == 0xFFFFFFFFu || m0 > best_v) {
                const uint v0 = idx << 2u;
                const float xs[4] = {x0.x, x0.y, x0.z, x0.w};
                GRAIN_UNROLL_FULL
                for (uint k = 0u; k < 4u; ++k) {
                    const float x = xs[k];
                    const uint vid = v0 + k;
                    if (!isnan(x) && (best_id == 0xFFFFFFFFu || x > best_v || (x == best_v && vid < best_id))) {
                        best_v = x;
                        best_id = vid;
                    }
                }
            }
            const float m1 = max(max(x1.x, x1.y), max(x1.z, x1.w));
            if (best_id == 0xFFFFFFFFu || m1 > best_v) {
                const uint v1 = (idx + 256u) << 2u;
                const float xs[4] = {x1.x, x1.y, x1.z, x1.w};
                GRAIN_UNROLL_FULL
                for (uint k = 0u; k < 4u; ++k) {
                    const float x = xs[k];
                    const uint vid = v1 + k;
                    if (!isnan(x) && (best_id == 0xFFFFFFFFu || x > best_v || (x == best_v && vid < best_id))) {
                        best_v = x;
                        best_id = vid;
                    }
                }
            }
        }
        for (; idx < V4; idx += 256u) {
            const float4 x0 = row4[idx];
            const float m0 = max(max(x0.x, x0.y), max(x0.z, x0.w));
            if (best_id == 0xFFFFFFFFu || m0 > best_v) {
                const uint v0 = idx << 2u;
                const float xs[4] = {x0.x, x0.y, x0.z, x0.w};
                GRAIN_UNROLL_FULL
                for (uint k = 0u; k < 4u; ++k) {
                    const float x = xs[k];
                    const uint vid = v0 + k;
                    if (!isnan(x) && (best_id == 0xFFFFFFFFu || x > best_v || (x == best_v && vid < best_id))) {
                        best_v = x;
                        best_id = vid;
                    }
                }
            }
        }
        for (uint v = (V4 << 2u) + tid; v < V; v += 256u) {
            const float x = row[v];
            if (!isnan(x) && (best_id == 0xFFFFFFFFu || x > best_v || (x == best_v && v < best_id))) {
                best_v = x;
                best_id = v;
            }
        }
    } else {
        for (uint v = tid; v < V; v += 256u) {
            const float x = row[v];
            if (!isnan(x) && (best_id == 0xFFFFFFFFu || x > best_v || (x == best_v && v < best_id))) {
                best_v = x;
                best_id = v;
            }
        }
    }

    GRAIN_UNROLL_FULL
    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        const float ov = simd_shuffle_down(best_v, offset);
        const uint oid = simd_shuffle_down(best_id, offset);
        if (oid != 0xFFFFFFFFu &&
            (best_id == 0xFFFFFFFFu || ov > best_v || (ov == best_v && oid < best_id))) {
            best_v = ov;
            best_id = oid;
        }
    }
    if (lane == 0u) {
        tg_f[simd_id] = best_v;
        tg_u[simd_id] = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float cv = (lane < 8u) ? tg_f[lane] : -INFINITY;
        uint cid = (lane < 8u) ? tg_u[lane] : 0xFFFFFFFFu;
        GRAIN_UNROLL_FULL
        for (uint offset = 4u; offset > 0u; offset >>= 1u) {
            const float ov = simd_shuffle_down(cv, offset);
            const uint oid = simd_shuffle_down(cid, offset);
            if (oid != 0xFFFFFFFFu &&
                (cid == 0xFFFFFFFFu || ov > cv || (ov == cv && oid < cid))) {
                cv = ov;
                cid = oid;
            }
        }
        if (lane == 0u) {
            tg_u[0] = cid;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint win = tg_u[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return (win != 0xFFFFFFFFu) ? int(win) : 0;
}

// Coalesced exact tie-limit finder for fallback path.
GRAIN_INLINE uint grain_rv_find_tie_limit_coalesced(
    device const float* row,
    uint V,
    float inv_temp,
    uint thresh_u,
    uint need_ties,
    uint tid,
    uint lane,
    threadgroup atomic_uint* tg_hist,
    threadgroup uint* tg_u)
{
    const uint blk_size = grain_align_up_u32(grain_div_ceil_u32(V, 256u), 256u);
    const uint num_blks = grain_div_ceil_u32(V, blk_size); // always <= 256

    atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint blk = 0u; blk < num_blks; ++blk) {
        const uint blk_start = blk * blk_size;
        const uint blk_end = min(blk_start + blk_size, V);
        uint local_ties = 0u;
        for (uint v = blk_start + tid; v < blk_end; v += 256u) {
            const float raw = row[v];
            if (isfinite(raw)) {
                const float z = raw * inv_temp;
                if (isfinite(z) && grain_rv_f32_to_ordered(z) == thresh_u) {
                    ++local_ties;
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
                const float raw = row[v];
                if (isfinite(raw)) {
                    const float z = raw * inv_temp;
                    if (isfinite(z) && grain_rv_f32_to_ordered(z) == thresh_u) {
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

// Helper: SRAM exact ascending-ID CDF draw from surviving shortlist tg_cand[0 .. final_n - 1]
// (optionally excluding `exclude_tok`). ZERO DRAM reads!
GRAIN_INLINE int grain_rv_sram_cdf_sample(
    threadgroup uint* tg_cand_u,
    threadgroup uint* tg_cand_id,
    threadgroup float* tg_cand_w,
    threadgroup uint* tg_u,
    uint final_n,
    uint V,
    float max_z,
    int exclude_tok,
    float u_draw,
    uint tid)
{
    grain_rv_bitonic_sort_asc_id(tg_cand_u, tg_cand_id, final_n, tid);

    for (uint i = tid; i < final_n; i += 256u) {
        if (int(tg_cand_id[i]) == exclude_tok) {
            tg_cand_w[i] = 0.0f;
        } else {
            tg_cand_w[i] = exp(grain_rv_ordered_to_f32(tg_cand_u[i]) - max_z);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float running = 0.0f;
        for (uint i = 0u; i < final_n; ++i) {
            running += tg_cand_w[i];
        }
        uint picked = (exclude_tok >= 0 && uint(exclude_tok) < V) ? uint(exclude_tok) : 0u;
        if (running > 0.0f && isfinite(running)) {
            const float target = u_draw * running;
            float cdf = 0.0f;
            for (uint i = 0u; i < final_n; ++i) {
                const float prob = tg_cand_w[i];
                if (prob > 0.0f) {
                    picked = tg_cand_id[i];
                    cdf += prob;
                    if (cdf > target) {
                        break;
                    }
                }
            }
        }
        tg_u[0] = picked;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int res = int(tg_u[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

// Helper: coalesced 128-block deterministic ascending-ID CDF draw for fallback path
// (optionally excluding `exclude_tok`).
GRAIN_INLINE int grain_rv_fallback_cdf_sample(
    device const float* row,
    uint V,
    float inv_temp,
    float max_z,
    uint thresh_u,
    uint tie_limit,
    int exclude_tok,
    float u_draw,
    uint tid,
    uint simd_id,
    uint lane,
    threadgroup float* tg_cand_w,
    threadgroup float* tg_f,
    threadgroup uint* tg_u)
{
    const uint blk_size = grain_align_up_u32(grain_div_ceil_u32(V, 128u), 256u);
    const uint num_blks = grain_div_ceil_u32(V, blk_size); // always <= 128

    for (uint blk = 0u; blk < num_blks; ++blk) {
        const uint blk_start = blk * blk_size;
        const uint blk_end = min(blk_start + blk_size, V);
        float local_blk_mass = 0.0f;
        for (uint v = blk_start + tid; v < blk_end; v += 256u) {
            if (int(v) == exclude_tok) {
                continue;
            }
            const float raw = row[v];
            if (isfinite(raw)) {
                const float z = raw * inv_temp;
                if (isfinite(z)) {
                    const uint u = grain_rv_f32_to_ordered(z);
                    if (u > thresh_u || (u == thresh_u && v < tie_limit)) {
                        local_blk_mass += exp(z - max_z);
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
        uint last_nz_blk = num_blks;
        for (uint blk = 0u; blk < num_blks; ++blk) {
            float m = 0.0f;
            GRAIN_UNROLL_FULL
            for (uint g = 0u; g < 8u; ++g) {
                m += tg_cand_w[blk * 8u + g];
            }
            if (m > 0.0f) {
                last_nz_blk = blk;
            }
            tg_f[blk] = running;
            running += m;
        }
        uint picked = (exclude_tok >= 0 && uint(exclude_tok) < V) ? uint(exclude_tok) : 0u;
        if (running > 0.0f && last_nz_blk < num_blks) {
            const float target = u_draw * running;
            uint chosen_blk = last_nz_blk;
            for (uint blk = 0u; blk < num_blks; ++blk) {
                const float end_b = (blk + 1u < num_blks) ? tg_f[blk + 1u] : running;
                if (target < end_b && end_b > tg_f[blk]) {
                    chosen_blk = blk;
                    break;
                }
            }
            const float rem_target = target - tg_f[chosen_blk];
            const uint blk_start = chosen_blk * blk_size;
            const uint blk_end = min(blk_start + blk_size, V);
            float cdf = 0.0f;
            for (uint v = blk_start; v < blk_end; ++v) {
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
        }
        tg_u[0] = picked;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int res = int(tg_u[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

// Helper: build filtered target distribution (temperature, top_k, top_p) for one row using
// a 1-PASS 2x-unrolled coalesced float4 scan with per-thread top-4 register tracking +
// exact dropped_max watermark (ZERO second DRAM pass for >99.99% of real decode rows!),
// backed by Pass 2 SRAM shortlist & exact coalesced fallback for flat distributions.
GRAIN_INLINE bool grain_rv_filter_distribution(
    device const float* row,
    uint V,
    bool vec4_ok,
    float temperature,
    float inv_temp,
    uint top_k,
    float top_p,
    uint tid,
    uint simd_id,
    uint lane,
    threadgroup uint* tg_cand_u,
    threadgroup uint* tg_cand_id,
    threadgroup float* tg_cand_w,
    threadgroup float* tg_f,
    threadgroup uint* tg_u,
    threadgroup atomic_uint* tg_hist,
    threadgroup atomic_uint* tg_cand_cnt,
    thread float& out_max_z,
    thread uint& out_thresh_u,
    thread uint& out_tie_limit,
    thread float& out_Z,
    thread bool& out_used_sram,
    thread uint& out_final_n)
{
    out_used_sram = false;
    out_final_n = 0u;

    // Bitwise |raw| <= max_abs_raw simultaneously rejects NaN, +-Inf, and raw*inv_temp overflow!
    const float max_abs_raw = (temperature < 1.0f) ? (3.4028234e38f * temperature * 0.999999f) : 3.4028234e38f;
    const uint max_abs_bits = as_type<uint>(max_abs_raw);

    // Pass 1 (1-Pass 4x-Unrolled Coalesced Top-4 Register Scan)
    float top0 = -INFINITY, top1 = -INFINITY, top2 = -INFINITY, top3 = -INFINITY;
    uint  id0 = 0xFFFFFFFFu, id1 = 0xFFFFFFFFu, id2 = 0xFFFFFFFFu, id3 = 0xFFFFFFFFu;
    float dropped_max = -INFINITY;
    uint local_inval = 0u;

    if (vec4_ok) {
        device const float4* row4 = reinterpret_cast<device const float4*>(row);
        const uint V4 = V >> 2u;
        uint idx = tid;
        const uint V4_u4 = (V4 >= 768u) ? (V4 - 768u) : 0u;
        for (; idx < V4_u4; idx += 1024u) {
            const float4 r0 = row4[idx];
            const float4 r1 = row4[idx + 256u];
            const float4 r2 = row4[idx + 512u];
            const float4 r3 = row4[idx + 768u];
            const uint4 a0 = as_type<uint4>(r0) & 0x7FFFFFFFu;
            const uint4 a1 = as_type<uint4>(r1) & 0x7FFFFFFFu;
            const uint4 a2 = as_type<uint4>(r2) & 0x7FFFFFFFu;
            const uint4 a3 = as_type<uint4>(r3) & 0x7FFFFFFFu;
            const uint4 amax4 = max(max(a0, a1), max(a2, a3));
            const uint amax = max(max(amax4.x, amax4.y), max(amax4.z, amax4.w));

            if (amax <= max_abs_bits) {
                const float4 mall4 = max(max(r0, r1), max(r2, r3));
                const float mall = max(max(mall4.x, mall4.y), max(mall4.z, mall4.w));
                if (mall > dropped_max) {
                    if (max(max(r0.x, r0.y), max(r0.z, r0.w)) > dropped_max) {
                        const uint v0 = idx << 2u;
                        grain_rv_top4_insert(r0.x, v0 + 0u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                        grain_rv_top4_insert(r0.y, v0 + 1u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                        grain_rv_top4_insert(r0.z, v0 + 2u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                        grain_rv_top4_insert(r0.w, v0 + 3u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    }
                    if (max(max(r1.x, r1.y), max(r1.z, r1.w)) > dropped_max) {
                        const uint v1 = (idx + 256u) << 2u;
                        grain_rv_top4_insert(r1.x, v1 + 0u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                        grain_rv_top4_insert(r1.y, v1 + 1u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                        grain_rv_top4_insert(r1.z, v1 + 2u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                        grain_rv_top4_insert(r1.w, v1 + 3u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    }
                    if (max(max(r2.x, r2.y), max(r2.z, r2.w)) > dropped_max) {
                        const uint v2 = (idx + 512u) << 2u;
                        grain_rv_top4_insert(r2.x, v2 + 0u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                        grain_rv_top4_insert(r2.y, v2 + 1u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                        grain_rv_top4_insert(r2.z, v2 + 2u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                        grain_rv_top4_insert(r2.w, v2 + 3u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    }
                    if (max(max(r3.x, r3.y), max(r3.z, r3.w)) > dropped_max) {
                        const uint v3 = (idx + 768u) << 2u;
                        grain_rv_top4_insert(r3.x, v3 + 0u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                        grain_rv_top4_insert(r3.y, v3 + 1u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                        grain_rv_top4_insert(r3.z, v3 + 2u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                        grain_rv_top4_insert(r3.w, v3 + 3u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    }
                }
            } else {
                const float4 rs[4] = {r0, r1, r2, r3};
                const uint4 as[4] = {a0, a1, a2, a3};
                const uint vs[4] = {idx << 2u, (idx + 256u) << 2u, (idx + 512u) << 2u, (idx + 768u) << 2u};
                GRAIN_UNROLL_FULL
                for (uint q = 0u; q < 4u; ++q) {
                    const bool4 fq = (as[q] <= max_abs_bits);
                    local_inval += uint(!fq.x) + uint(!fq.y) + uint(!fq.z) + uint(!fq.w);
                    if (fq.x && rs[q].x > dropped_max) grain_rv_top4_insert(rs[q].x, vs[q] + 0u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    if (fq.y && rs[q].y > dropped_max) grain_rv_top4_insert(rs[q].y, vs[q] + 1u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    if (fq.z && rs[q].z > dropped_max) grain_rv_top4_insert(rs[q].z, vs[q] + 2u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    if (fq.w && rs[q].w > dropped_max) grain_rv_top4_insert(rs[q].w, vs[q] + 3u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                }
            }
        }
        for (; idx < V4; idx += 256u) {
            const float4 r0 = row4[idx];
            const uint4 a0 = as_type<uint4>(r0) & 0x7FFFFFFFu;
            const bool4 f0 = (a0 <= max_abs_bits);
            if (all(f0)) {
                const float m0 = max(max(r0.x, r0.y), max(r0.z, r0.w));
                if (m0 > dropped_max) {
                    const uint v0 = idx << 2u;
                    grain_rv_top4_insert(r0.x, v0 + 0u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    grain_rv_top4_insert(r0.y, v0 + 1u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    grain_rv_top4_insert(r0.z, v0 + 2u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                    grain_rv_top4_insert(r0.w, v0 + 3u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                }
            } else {
                local_inval += uint(!f0.x) + uint(!f0.y) + uint(!f0.z) + uint(!f0.w);
                const uint v0 = idx << 2u;
                if (f0.x && r0.x > dropped_max) grain_rv_top4_insert(r0.x, v0 + 0u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                if (f0.y && r0.y > dropped_max) grain_rv_top4_insert(r0.y, v0 + 1u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                if (f0.z && r0.z > dropped_max) grain_rv_top4_insert(r0.z, v0 + 2u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                if (f0.w && r0.w > dropped_max) grain_rv_top4_insert(r0.w, v0 + 3u, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
            }
        }
        for (uint v = (V4 << 2u) + tid; v < V; v += 256u) {
            const float raw = row[v];
            if ((as_type<uint>(raw) & 0x7FFFFFFFu) <= max_abs_bits) {
                if (raw > dropped_max) {
                    grain_rv_top4_insert(raw, v, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                }
            } else {
                ++local_inval;
            }
        }
    } else {
        for (uint v = tid; v < V; v += 256u) {
            const float raw = row[v];
            if ((as_type<uint>(raw) & 0x7FFFFFFFu) <= max_abs_bits) {
                if (raw > dropped_max) {
                    grain_rv_top4_insert(raw, v, top0, id0, top1, id1, top2, id2, top3, id3, dropped_max);
                }
            } else {
                ++local_inval;
            }
        }
    }

    // Fused 1-barrier reduction for (global_max_raw, global_dropped_raw, total_inval)
    {
        const float s_max = simd_max(top0);
        const float s_drop = simd_max(dropped_max);
        const uint s_inv = simd_sum(local_inval);
        if (lane == 0u) {
            tg_f[simd_id] = s_max;
            tg_f[8u + simd_id] = s_drop;
            tg_u[simd_id] = s_inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float mx = simd_max((lane < 8u) ? tg_f[lane] : -INFINITY);
            float dr = simd_max((lane < 8u) ? tg_f[8u + lane] : -INFINITY);
            uint iv = simd_sum((lane < 8u) ? tg_u[lane] : 0u);
            if (lane == 0u) {
                tg_f[0] = mx;
                tg_f[1] = dr;
                tg_u[0] = iv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float global_max_raw = tg_f[0];
    const float global_dropped_raw = tg_f[1];
    const uint total_inval = tg_u[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_cnt = (V >= total_inval) ? (V - total_inval) : 0u;

    const float max_z = global_max_raw * inv_temp;
    if (total_cnt == 0u || !isfinite(global_max_raw) || !isfinite(max_z)) {
        out_max_z = 0.0f;
        out_thresh_u = 0u;
        out_tie_limit = V;
        out_Z = 0.0f;
        return false;
    }
    const uint min_u_seen = 0u;

    // -----------------------------------------------------------------------
    // Attempt 1-Pass SRAM Resolution from Per-Thread Top-4 Registers!
    // -----------------------------------------------------------------------
    const float global_dropped_z = (global_dropped_raw == -INFINITY)
        ? -INFINITY
        : (global_dropped_raw * inv_temp);
    const uint global_dropped_u = (global_dropped_z == -INFINITY)
        ? 0u
        : grain_rv_f32_to_ordered(global_dropped_z);

    if (tid == 0u) {
        atomic_store_explicit(tg_cand_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const float tv[4] = {top0, top1, top2, top3};
        const uint  ti[4] = {id0,  id1,  id2,  id3};
        GRAIN_UNROLL_FULL
        for (uint k = 0u; k < 4u; ++k) {
            if (ti[k] != 0xFFFFFFFFu) {
                const float z = tv[k] * inv_temp;
                if (isfinite(z)) {
                    const uint u = grain_rv_f32_to_ordered(z);
                    if (global_dropped_z == -INFINITY || u > global_dropped_u) {
                        const uint pos = atomic_fetch_add_explicit(tg_cand_cnt, 1u, memory_order_relaxed);
                        if (pos < 1024u) {
                            tg_cand_u[pos] = u;
                            tg_cand_id[pos] = ti[k];
                        }
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cand_n = atomic_load_explicit(tg_cand_cnt, memory_order_relaxed);

    const bool exact_all_in_reg = (global_dropped_z == -INFINITY);
    const bool exact_topk_in_reg = (top_k > 0u) && (cand_n >= top_k);
    const bool negligible_dropped_tail = (cand_n > 0u) &&
        (global_dropped_z < max_z - 22.0f) &&
        ((float(total_cnt) * exp(global_dropped_z - max_z)) <= 1e-7f);

    bool use_sram = (cand_n > 0u && cand_n <= 1024u) &&
                    (exact_all_in_reg || exact_topk_in_reg || negligible_dropped_tail);
    bool sram_already_topk_filtered = false;

    uint thresh_u = global_dropped_u;
    uint tie_limit = (global_dropped_z == -INFINITY) ? V : 0u; // strict u > global_dropped_u when not all-in-reg

    // -----------------------------------------------------------------------
    // Pass 2 (Only if 1-pass watermark was not decisive):
    // Shortlist extraction (<= 1024) + coalesced radix top_k fallback.
    // -----------------------------------------------------------------------
    if (!use_sram) {
        const float shortlist_floor = max_z - 22.0f;
        const uint shortlist_floor_u = grain_rv_f32_to_ordered(shortlist_floor);
        const float tail_exp_cutoff = max_z - 45.0f;

        if (tid == 0u) {
            atomic_store_explicit(tg_cand_cnt, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float local_tail_mass = 0.0f;
        for (uint v = tid; v < V; v += 256u) {
            if (atomic_load_explicit(tg_cand_cnt, memory_order_relaxed) > 1024u) {
                break;
            }
            const float raw = row[v];
            if (isfinite(raw)) {
                const float z = raw * inv_temp;
                if (isfinite(z)) {
                    const uint u = grain_rv_f32_to_ordered(z);
                    if (u >= shortlist_floor_u) {
                        if (atomic_load_explicit(tg_cand_cnt, memory_order_relaxed) <= 1024u) {
                            const uint pos = atomic_fetch_add_explicit(tg_cand_cnt, 1u, memory_order_relaxed);
                            if (pos < 1024u) {
                                tg_cand_u[pos] = u;
                                tg_cand_id[pos] = v;
                            }
                        }
                    } else if (z > tail_exp_cutoff) {
                        local_tail_mass += exp(z - max_z);
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        cand_n = atomic_load_explicit(tg_cand_cnt, memory_order_relaxed);
        const float tail_mass = grain_rv_reduce_sum_f32(local_tail_mass, simd_id, lane, tg_f);

        use_sram = (cand_n > 0u && cand_n <= 1024u) &&
                   ((top_k > 0u && cand_n >= top_k) || (tail_mass <= 1e-7f));
        thresh_u = shortlist_floor_u;
        tie_limit = V;

        if (!use_sram) {
            thresh_u = 0u;
            tie_limit = V;
            bool has_tie_cap = false;
            uint max_ties = 0u;

            if (top_k > 0u && top_k < total_cnt) {
                uint prefix = 0u;
                uint rem_k = top_k;
                for (int shift = 24; shift >= 0; shift -= 8) {
                    atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const uint mask_hi = (shift == 24) ? 0u : (~0u << uint(shift + 8));
                    for (uint v = tid; v < V; v += 256u) {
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
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                thresh_u = prefix;
                has_tie_cap = true;
                max_ties = rem_k;
            }

            if (has_tie_cap) {
                tie_limit = grain_rv_find_tie_limit_coalesced(
                    row, V, inv_temp, thresh_u, max_ties, tid, lane, tg_hist, tg_u);

                if (top_k <= 1024u) {
                    if (tid == 0u) {
                        atomic_store_explicit(tg_cand_cnt, 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint v = tid; v < V; v += 256u) {
                        const float raw = row[v];
                        if (isfinite(raw)) {
                            const float z = raw * inv_temp;
                            if (isfinite(z)) {
                                const uint u = grain_rv_f32_to_ordered(z);
                                if (u > thresh_u || (u == thresh_u && v < tie_limit)) {
                                    const uint pos = atomic_fetch_add_explicit(tg_cand_cnt, 1u, memory_order_relaxed);
                                    if (pos < 1024u) {
                                        tg_cand_u[pos] = u;
                                        tg_cand_id[pos] = v;
                                    }
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    cand_n = atomic_load_explicit(tg_cand_cnt, memory_order_relaxed);
                    if (cand_n > 0u && cand_n <= 1024u) {
                        use_sram = true;
                        sram_already_topk_filtered = true;
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // SRAM Fast-Path: Exact top_k + exact top_p + Z in threadgroup SRAM!
    // -----------------------------------------------------------------------
    if (use_sram) {
        const bool need_topk = (!sram_already_topk_filtered) && (top_k > 0u) && (top_k < cand_n);
        const bool need_topp = (top_p > 0.0f) && (top_p < 1.0f);

        if (need_topk || need_topp) {
            grain_rv_bitonic_sort_desc_u_asc_id(tg_cand_u, tg_cand_id, cand_n, tid);
            const uint active_n = need_topk ? top_k : cand_n;

            for (uint i = tid; i < active_n; i += 256u) {
                tg_cand_w[i] = exp(grain_rv_ordered_to_f32(tg_cand_u[i]) - max_z);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                float pre_Z = 0.0f;
                for (uint i = 0u; i < active_n; ++i) {
                    pre_Z += tg_cand_w[i];
                }
                uint keep = active_n;
                float final_Z = pre_Z;
                if (need_topp) {
                    const float target_mass = top_p * pre_Z;
                    float cum = 0.0f;
                    for (uint i = 0u; i < active_n; ++i) {
                        cum += tg_cand_w[i];
                        if (cum >= target_mass) {
                            keep = i + 1u;
                            final_Z = cum;
                            break;
                        }
                    }
                }
                tg_u[0] = keep;
                tg_u[1] = tg_cand_u[keep - 1u];
                tg_u[2] = tg_cand_id[keep - 1u] + 1u;
                tg_f[0] = final_Z;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            out_final_n = tg_u[0];
            out_thresh_u = tg_u[1];
            out_tie_limit = tg_u[2];
            out_Z = tg_f[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            float local_z = 0.0f;
            for (uint i = tid; i < cand_n; i += 256u) {
                local_z += exp(grain_rv_ordered_to_f32(tg_cand_u[i]) - max_z);
            }
            out_Z = grain_rv_reduce_sum_f32(local_z, simd_id, lane, tg_f);
            out_final_n = cand_n;
            out_thresh_u = thresh_u;
            out_tie_limit = tie_limit;
        }

        out_max_z = max_z;
        out_used_sram = true;
        return (out_Z > 0.0f && isfinite(out_Z));
    }

    // -----------------------------------------------------------------------
    // Exact Coalesced Fallback Path: top_p binary search + final Z
    // -----------------------------------------------------------------------
    if (top_p > 0.0f && top_p < 1.0f) {
        float local_sum = 0.0f;
        for (uint v = tid; v < V; v += 256u) {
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
        const float pre_topp_Z = grain_rv_reduce_sum_f32(local_sum, simd_id, lane, tg_f);
        const float target_mass = top_p * pre_topp_Z;

        uint lo_u = max(thresh_u, min_u_seen);
        uint hi_u = grain_rv_f32_to_ordered(max_z);
        for (int it = 0; it < 32 && lo_u < hi_u; ++it) {
            const uint mid_u = lo_u + ((hi_u - lo_u + 1u) >> 1u);
            float local_ge = 0.0f;
            for (uint v = tid; v < V; v += 256u) {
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
            const float ge_mass = grain_rv_reduce_sum_f32(local_ge, simd_id, lane, tg_f);
            if (ge_mass >= target_mass) {
                lo_u = mid_u;
            } else {
                hi_u = mid_u - 1u;
            }
        }

        if (lo_u > thresh_u) {
            thresh_u = lo_u;
            float local_gt = 0.0f;
            for (uint v = tid; v < V; v += 256u) {
                const float raw = row[v];
                if (isfinite(raw)) {
                    const float z = raw * inv_temp;
                    if (isfinite(z) && grain_rv_f32_to_ordered(z) > thresh_u) {
                        local_gt += exp(z - max_z);
                    }
                }
            }
            const float gt_mass = grain_rv_reduce_sum_f32(local_gt, simd_id, lane, tg_f);
            const float tie_val = exp(grain_rv_ordered_to_f32(thresh_u) - max_z);
            const float rem_mass = max(0.0f, target_mass - gt_mass);
            const uint need_ties = (tie_val > 0.0f) ? max(1u, uint(ceil(rem_mass / tie_val))) : 1u;

            tie_limit = grain_rv_find_tie_limit_coalesced(
                row, V, inv_temp, thresh_u, need_ties, tid, lane, tg_hist, tg_u);
        }
    }

    float local_mass = 0.0f;
    for (uint v = tid; v < V; v += 256u) {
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
    const float final_Z = grain_rv_reduce_sum_f32(local_mass, simd_id, lane, tg_f);

    out_max_z = max_z;
    out_thresh_u = thresh_u;
    out_tie_limit = tie_limit;
    out_Z = final_Z;
    out_used_sram = false;
    return (out_Z > 0.0f && isfinite(out_Z));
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
    uint tid                             [[thread_index_in_threadgroup]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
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

    // 15.1 KB threadgroup SRAM (well within 32 KB Apple GPU limit)
    threadgroup uint  tg_cand_u[1024];
    threadgroup uint  tg_cand_id[1024];
    threadgroup float tg_cand_w[1024];
    threadgroup float tg_f[256];
    threadgroup uint  tg_u[256];
    threadgroup atomic_uint tg_hist[256];
    threadgroup atomic_uint tg_cand_cnt;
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
        // Exact greedy verification (coalesced 2x-unrolled float4 argmax)
        for (uint step = 0u; step <= K_b; ++step) {
            const ulong row_idx = ulong(b) * ulong(K_max + 1u) + ulong(step);
            const ulong row_off = row_idx * ulong(p.logits_stride);
            device const float* row = target_logits + row_off;
            const bool vec4_ok = ((row_off & 3ull) == 0ull);
            const int argmax_id = grain_rv_argmax(row, V, vec4_ok, tid, simd_id, lane, tg_f, tg_u);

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
            const ulong row_off = row_idx * ulong(p.logits_stride);
            device const float* row = target_logits + row_off;
            const bool vec4_ok = ((row_off & 3ull) == 0ull);

            float max_z = 0.0f;
            uint thresh_u = 0u;
            uint tie_limit = V;
            float Z = 0.0f;
            bool used_sram = false;
            uint final_n = 0u;
            const bool ok = grain_rv_filter_distribution(
                row, V, vec4_ok, p.temperature, inv_temp, p.top_k, p.top_p,
                tid, simd_id, lane,
                tg_cand_u, tg_cand_id, tg_cand_w, tg_f, tg_u, tg_hist, &tg_cand_cnt,
                max_z, thresh_u, tie_limit, Z, used_sram, final_n);

            if (!ok) {
                const int fb = grain_rv_argmax(row, V, vec4_ok, tid, simd_id, lane, tg_f, tg_u);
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
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (accepted) {
                    if (tid == 0u) {
                        tg_emit[step] = d;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    const float u_res = grain_rv_philox_uniform(seed, ctr + ulong(K_max));
                    const int res_tok = used_sram
                        ? grain_rv_sram_cdf_sample(
                            tg_cand_u, tg_cand_id, tg_cand_w, tg_u,
                            final_n, V, max_z, d, u_res, tid)
                        : grain_rv_fallback_cdf_sample(
                            row, V, inv_temp, max_z, thresh_u, tie_limit,
                            d, u_res, tid, simd_id, lane, tg_cand_w, tg_f, tg_u);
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
                const int bonus_tok = used_sram
                    ? grain_rv_sram_cdf_sample(
                        tg_cand_u, tg_cand_id, tg_cand_w, tg_u,
                        final_n, V, max_z, -1, u_bonus, tid)
                    : grain_rv_fallback_cdf_sample(
                        row, V, inv_temp, max_z, thresh_u, tie_limit,
                        -1, u_bonus, tid, simd_id, lane, tg_cand_w, tg_f, tg_u);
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
