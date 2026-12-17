#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/moe.h"

using namespace metal;
using namespace mpp::tensor_ops;

GRAIN_INLINE float moe_grouped_sigmoid_f32(float z) {
    if (z >= 0.0f) {
        const float e = exp(-z);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(z);
    return e / (1.0f + e);
}

GRAIN_INLINE float moe_grouped_clamp_tanh(float x) {
    return tanh(clamp(x, -10.0f, 10.0f));
}

GRAIN_INLINE bfloat moe_grouped_ue8m0_to_bfloat_fast(uchar e) {
    return as_type<bfloat>(select(ushort(uint(e) << 7u), ushort(0x0040u), e == uchar(0u)));
}

GRAIN_INLINE void moe_grouped_unpack_mxfp8_8_bf16(ulong raw8,
                                                  bfloat sc_bf,
                                                  threadgroup bfloat4* dst4) {
    const packed_vec<uchar, 8> bytes = as_type<packed_vec<uchar, 8>>(raw8);
    const vec<bfloat, 8> u = grain_unpack_fp8_e4m3_8<bfloat>(bytes);
    dst4[0] = bfloat4(u[0], u[1], u[2], u[3]) * sc_bf;
    dst4[1] = bfloat4(u[4], u[5], u[6], u[7]) * sc_bf;
}

// ===========================================================================
// 1. moe_sort_tokens_by_expert: Single-TG GPU Expert Histogram + Prefix Sum +
//    Slot Scatter + Active Tile Descriptor Builder (E <= 512, M <= 2048).
// ===========================================================================
//
// Dispatch:
//   threadgroupsPerGrid   = (1, 1, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void moe_sort_tokens_by_expert(
    device const int* topk_ids           [[buffer(0)]], // [M * top_k]
    device uint* expert_counts           [[buffer(1)]], // [E]
    device uint* expert_offsets          [[buffer(2)]], // [E + 1]
    device uint* sorted_token_slots      [[buffer(3)]], // [M * top_k]
    device uint* tile_expert_id          [[buffer(4)]], // [max_tiles]
    device uint* tile_m_start            [[buffer(5)]], // [max_tiles]
    device uint* tile_m_count            [[buffer(6)]], // [max_tiles]
    device uint* num_active_tiles        [[buffer(7)]], // [1]
    constant GrainMoeGroupedNaxParams& p [[buffer(8)]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    const uint E = min(p.num_experts, 512u);
    const uint total_slots = p.M * p.top_k;
    const uint eff_tile_m = clamp(p.tile_m, 1u, 128u);

    threadgroup atomic_uint tg_cnt[512];
    threadgroup atomic_uint tg_cursor[512];
    threadgroup atomic_uint tg_skip_cursor;
    threadgroup uint tg_sg_cnt[16];
    threadgroup uint tg_sg_tiles[16];

    atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_cnt[tid + 256u], 0u, memory_order_relaxed);
    if (tid == 0u) {
        atomic_store_explicit(&tg_skip_cursor, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < total_slots; s += 256u) {
        const int eid = topk_ids[s];
        if (eid >= 0 && uint(eid) < E) {
            atomic_fetch_add_explicit(&tg_cnt[uint(eid)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c0 = 0u, c1 = 0u;
    uint nt0 = 0u, nt1 = 0u;
    if (tid < E) {
        c0 = atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed);
        nt0 = (c0 > 0u) ? grain_div_ceil_u32(c0, eff_tile_m) : 0u;
    }
    if (tid + 256u < E) {
        c1 = atomic_load_explicit(&tg_cnt[tid + 256u], memory_order_relaxed);
        nt1 = (c1 > 0u) ? grain_div_ceil_u32(c1, eff_tile_m) : 0u;
    }

    const uint ex_c0 = simd_prefix_exclusive_sum(c0);
    const uint ex_t0 = simd_prefix_exclusive_sum(nt0);
    const uint ex_c1 = simd_prefix_exclusive_sum(c1);
    const uint ex_t1 = simd_prefix_exclusive_sum(nt1);

    if (lane == 31u) {
        tg_sg_cnt[simd_id] = ex_c0 + c0;
        tg_sg_tiles[simd_id] = ex_t0 + nt0;
        tg_sg_cnt[8u + simd_id] = ex_c1 + c1;
        tg_sg_tiles[8u + simd_id] = ex_t1 + nt1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run_c = 0u;
        uint run_t = 0u;
        for (uint i = 0u; i < 16u; ++i) {
            const uint vc = tg_sg_cnt[i];
            const uint vt = tg_sg_tiles[i];
            tg_sg_cnt[i] = run_c;
            tg_sg_tiles[i] = run_t;
            run_c += vc;
            run_t += vt;
        }
        expert_offsets[E] = run_c;
        num_active_tiles[0] = min(run_t, p.max_tiles);
        atomic_store_explicit(&tg_skip_cursor, run_c, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < E) {
        const uint off0 = ex_c0 + tg_sg_cnt[simd_id];
        const uint toff0 = ex_t0 + tg_sg_tiles[simd_id];
        expert_counts[tid] = c0;
        expert_offsets[tid] = off0;
        atomic_store_explicit(&tg_cursor[tid], off0, memory_order_relaxed);
        for (uint t = 0u; t < nt0; ++t) {
            const uint tile_idx = toff0 + t;
            if (tile_idx < p.max_tiles) {
                tile_expert_id[tile_idx] = tid;
                tile_m_start[tile_idx] = off0 + t * eff_tile_m;
                tile_m_count[tile_idx] = min(eff_tile_m, c0 - t * eff_tile_m);
            }
        }
    }
    if (tid + 256u < E) {
        const uint e1 = tid + 256u;
        const uint off1 = ex_c1 + tg_sg_cnt[8u + simd_id];
        const uint toff1 = ex_t1 + tg_sg_tiles[8u + simd_id];
        expert_counts[e1] = c1;
        expert_offsets[e1] = off1;
        atomic_store_explicit(&tg_cursor[e1], off1, memory_order_relaxed);
        for (uint t = 0u; t < nt1; ++t) {
            const uint tile_idx = toff1 + t;
            if (tile_idx < p.max_tiles) {
                tile_expert_id[tile_idx] = e1;
                tile_m_start[tile_idx] = off1 + t * eff_tile_m;
                tile_m_count[tile_idx] = min(eff_tile_m, c1 - t * eff_tile_m);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < total_slots; s += 256u) {
        const int eid = topk_ids[s];
        if (eid >= 0 && uint(eid) < E) {
            const uint pos = atomic_fetch_add_explicit(&tg_cursor[uint(eid)], 1u, memory_order_relaxed);
            sorted_token_slots[pos] = s;
        } else {
            const uint pos = atomic_fetch_add_explicit(&tg_skip_cursor, 1u, memory_order_relaxed);
            sorted_token_slots[pos] = s;
        }
    }
}

// ===========================================================================
// 1B. moe_gather_sorted_a_bf16: Gather token activations into expert-sorted
//     contiguous [M * top_k, K] buffer ONCE so downstream grouped NAX GEMMs
//     stream A directly from L1 device memory (16 KiB TG SRAM, 1 barrier/K-step,
//     full 23-26 TF Apple10 NAX throughput!).
// ===========================================================================
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(K, 256 * 4), M * top_k, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void moe_gather_sorted_a_bf16(
    device const bfloat* A               [[buffer(0)]], // [M, a_stride]
    device const uint* sorted_token_slots[[buffer(1)]], // [M * top_k]
    device const uint* expert_offsets    [[buffer(2)]], // [E + 1]
    device bfloat* A_sorted              [[buffer(3)]], // [M * top_k, a_stride]
    constant GrainMoeGroupedNaxParams& p [[buffer(4)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]])
{
    const uint pos = tgid.y;
    const uint total_slots = p.M * p.top_k;
    if (pos >= total_slots) {
        return;
    }
    const uint total_valid = expert_offsets[p.num_experts];
    const uint k0 = (tgid.x * 256u + tid) * 4u;
    if (k0 >= p.K) {
        return;
    }
    const ulong dst_off = grain_offset_2d(pos, p.a_stride, k0);
    if (pos >= total_valid) {
        if (k0 + 4u <= p.K) {
            *reinterpret_cast<device bfloat4*>(A_sorted + dst_off) = bfloat4(bfloat(0.0f));
        } else {
            for (uint j = 0u; j < 4u && (k0 + j) < p.K; ++j) {
                A_sorted[dst_off + j] = bfloat(0.0f);
            }
        }
        return;
    }
    const uint slot = sorted_token_slots[pos];
    const uint src_row = (p.a_indexed_by_token != 0u) ? (slot / p.top_k) : slot;
    const ulong src_off = grain_offset_2d(src_row, p.a_stride, k0);
    if (k0 + 4u <= p.K) {
        *reinterpret_cast<device bfloat4*>(A_sorted + dst_off) =
            *reinterpret_cast<device const bfloat4*>(A + src_off);
    } else {
        for (uint j = 0u; j < 4u && (k0 + j) < p.K; ++j) {
            A_sorted[dst_off + j] = A[src_off + j];
        }
    }
}

// ===========================================================================
// Staging helpers for Grouped NAX MoE GEMM (64-bit ulong expert offsets!)
// ===========================================================================

// Direct zero-fcvt FP4 E2M1 -> BF16 decode via 32-byte register-resident LUT + native BF16 scale mul!
constant bfloat kMoeFp4E2M1Bf16[16] = {
    bfloat(0.0f),  bfloat(0.5f),  bfloat(1.0f),  bfloat(1.5f),
    bfloat(2.0f),  bfloat(3.0f),  bfloat(4.0f),  bfloat(6.0f),
    bfloat(-0.0f), bfloat(-0.5f), bfloat(-1.0f), bfloat(-1.5f),
    bfloat(-2.0f), bfloat(-3.0f), bfloat(-4.0f), bfloat(-6.0f),
};

GRAIN_INLINE bfloat4 moe_nvfp4_4_bf16(uint packed4, bfloat sc_bf) {
    return bfloat4(
        kMoeFp4E2M1Bf16[packed4 & 15u],
        kMoeFp4E2M1Bf16[(packed4 >> 4u) & 15u],
        kMoeFp4E2M1Bf16[(packed4 >> 8u) & 15u],
        kMoeFp4E2M1Bf16[(packed4 >> 12u) & 15u]
    ) * sc_bf;
}

struct MoeNvfp4Prefetch {
    uint4 raw;
    ushort sc01;
};

struct MoeMxfp8Prefetch {
    ulong r0, r1, r2, r3;
    uchar sc;
};

template <bool FullTile>
GRAIN_INLINE MoeNvfp4Prefetch moe_load_nvfp4_b_tile(
    device const uchar* W_packed,
    device const uchar* W_scales,
    ulong expert_base_row,
    uint n0,
    uint k_base,
    uint tid,
    uint b_row_bytes,
    constant GrainMoeGroupedNaxParams& p)
{
    const uint ln = tid >> 1u;      // 0..63
    const uint half_row = tid & 1u; // 0..1
    const uint gn = n0 + ln;
    const uint k_chunk = k_base + (half_row << 5u);

    MoeNvfp4Prefetch pf;
    if (FullTile || (gn < p.N && k_chunk + 32u <= p.K)) {
        const ulong row = expert_base_row + ulong(gn);
        const ulong w_off = row * ulong(b_row_bytes) + ulong(k_chunk >> 1u);
        pf.raw = *reinterpret_cast<device const uint4*>(W_packed + w_off);
        const ulong s_off = row * ulong(p.b_scale_stride) + ulong(k_chunk >> 4u);
        pf.sc01 = *reinterpret_cast<device const ushort*>(W_scales + s_off);
    } else {
        pf.raw = uint4(0u);
        pf.sc01 = 0u;
    }
    return pf;
}

GRAIN_INLINE void moe_unpack_nvfp4_b_tile(
    threadgroup bfloat* dst,
    MoeNvfp4Prefetch pf,
    uint tid)
{
    const uint ln = tid >> 1u;
    const uint half_row = tid & 1u;
    threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(
        dst + (ln << 6u) + (half_row << 5u));
    const bfloat sc0 = bfloat(grain_fp8_e4m3_nonneg_to_float(uchar(pf.sc01 & 0xFFu)));
    const bfloat sc1 = bfloat(grain_fp8_e4m3_nonneg_to_float(uchar(pf.sc01 >> 8u)));

    dst4[0] = moe_nvfp4_4_bf16(pf.raw.x, sc0);
    dst4[1] = moe_nvfp4_4_bf16(pf.raw.x >> 16u, sc0);
    dst4[2] = moe_nvfp4_4_bf16(pf.raw.y, sc0);
    dst4[3] = moe_nvfp4_4_bf16(pf.raw.y >> 16u, sc0);
    dst4[4] = moe_nvfp4_4_bf16(pf.raw.z, sc1);
    dst4[5] = moe_nvfp4_4_bf16(pf.raw.z >> 16u, sc1);
    dst4[6] = moe_nvfp4_4_bf16(pf.raw.w, sc1);
    dst4[7] = moe_nvfp4_4_bf16(pf.raw.w >> 16u, sc1);
}

template <bool FullTile>
GRAIN_INLINE void moe_stage_nvfp4_b_tile(
    threadgroup bfloat* dst,
    device const uchar* W_packed,
    device const uchar* W_scales,
    ulong expert_base_row,
    uint n0,
    uint k_base,
    uint tid,
    uint b_row_bytes,
    constant GrainMoeGroupedNaxParams& p)
{
    const uint ln = tid >> 1u;
    const uint half_row = tid & 1u;
    const uint gn = n0 + ln;
    const uint k_chunk = k_base + (half_row << 5u);
    threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(
        dst + (ln << 6u) + (half_row << 5u));

    if (FullTile || (gn < p.N && k_chunk + 32u <= p.K)) {
        MoeNvfp4Prefetch pf = moe_load_nvfp4_b_tile<FullTile>(
            W_packed, W_scales, expert_base_row, n0, k_base, tid, b_row_bytes, p);
        moe_unpack_nvfp4_b_tile(dst, pf, tid);
    } else if (gn < p.N && k_chunk < p.K) {
        const ulong row = expert_base_row + ulong(gn);
        const ulong w_off = row * ulong(b_row_bytes) + ulong(k_chunk >> 1u);
        const ulong s_off = row * ulong(p.b_scale_stride) + ulong(k_chunk >> 4u);
        const bfloat sc0 = bfloat(grain_fp8_e4m3_nonneg_to_float(W_scales[s_off]));
        const bfloat sc1 = ((k_chunk + 16u) < p.K)
            ? bfloat(grain_fp8_e4m3_nonneg_to_float(W_scales[s_off + 1ull]))
            : bfloat(0.0f);
        const uint rem = p.K - k_chunk;
        for (uint j = 0u; j < 8u; ++j) {
            const uint k_el = j * 4u;
            if (k_el + 4u <= rem) {
                const ushort p4 = *reinterpret_cast<device const ushort*>(W_packed + w_off + ulong(j * 2u));
                dst4[j] = moe_nvfp4_4_bf16(uint(p4), (j < 4u) ? sc0 : sc1);
            } else {
                dst4[j] = bfloat4(bfloat(0.0f));
            }
        }
    } else {
        GRAIN_UNROLL_FULL
        for (uint j = 0u; j < 8u; ++j) {
            dst4[j] = bfloat4(bfloat(0.0f));
        }
    }
}

template <bool FullTile>
GRAIN_INLINE MoeMxfp8Prefetch moe_load_mxfp8_b_tile(
    device const uchar* W_packed,
    device const uchar* W_scales,
    ulong expert_base_row,
    uint n0,
    uint k_base,
    uint tid,
    constant GrainMoeGroupedNaxParams& p)
{
    const uint ln = tid >> 1u;
    const uint half_row = tid & 1u;
    const uint gn = n0 + ln;
    const uint k_chunk = k_base + (half_row << 5u);
    MoeMxfp8Prefetch pf;
    if (FullTile || (gn < p.N && k_chunk + 32u <= p.K)) {
        const ulong row = expert_base_row + ulong(gn);
        const ulong w_off = row * ulong(p.b_stride) + ulong(k_chunk);
        const device ulong* src8 = reinterpret_cast<device const ulong*>(W_packed + w_off);
        pf.r0 = src8[0];
        pf.r1 = src8[1];
        pf.r2 = src8[2];
        pf.r3 = src8[3];
        const ulong s_off = row * ulong(p.b_scale_stride) + ulong(k_chunk >> 5u);
        pf.sc = W_scales[s_off];
    } else {
        pf.r0 = 0ull; pf.r1 = 0ull; pf.r2 = 0ull; pf.r3 = 0ull; pf.sc = 0u;
    }
    return pf;
}

GRAIN_INLINE void moe_unpack_mxfp8_b_tile(
    threadgroup bfloat* dst,
    MoeMxfp8Prefetch pf,
    uint tid)
{
    const uint ln = tid >> 1u;
    const uint half_row = tid & 1u;
    threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(
        dst + (ln << 6u) + (half_row << 5u));
    const bfloat sc_bf = moe_grouped_ue8m0_to_bfloat_fast(pf.sc);
    moe_grouped_unpack_mxfp8_8_bf16(pf.r0, sc_bf, dst4 + 0);
    moe_grouped_unpack_mxfp8_8_bf16(pf.r1, sc_bf, dst4 + 2);
    moe_grouped_unpack_mxfp8_8_bf16(pf.r2, sc_bf, dst4 + 4);
    moe_grouped_unpack_mxfp8_8_bf16(pf.r3, sc_bf, dst4 + 6);
}

template <bool FullTile>
GRAIN_INLINE void moe_stage_mxfp8_b_tile(
    threadgroup bfloat* dst,
    device const uchar* W_packed,
    device const uchar* W_scales,
    ulong expert_base_row,
    uint n0,
    uint k_base,
    uint tid,
    constant GrainMoeGroupedNaxParams& p)
{
    const uint ln = tid >> 1u;
    const uint half_row = tid & 1u;
    const uint gn = n0 + ln;
    const uint k_chunk = k_base + (half_row << 5u);

    threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(
        dst + (ln << 6u) + (half_row << 5u));

    if (FullTile || (gn < p.N && k_chunk + 32u <= p.K)) {
        MoeMxfp8Prefetch pf = moe_load_mxfp8_b_tile<FullTile>(
            W_packed, W_scales, expert_base_row, n0, k_base, tid, p);
        moe_unpack_mxfp8_b_tile(dst, pf, tid);
    } else if (gn < p.N && k_chunk < p.K) {
        const ulong row = expert_base_row + ulong(gn);
        const ulong w_off = row * ulong(p.b_stride) + ulong(k_chunk);
        const ulong s_off = row * ulong(p.b_scale_stride) + ulong(k_chunk >> 5u);
        const float sc = grain_ue8m0_to_float(W_scales[s_off]);
        const uint rem = p.K - k_chunk;
        threadgroup bfloat* dst1 = dst + (ln << 6u) + (half_row << 5u);
        for (uint j = 0u; j < 32u; ++j) {
            if (j < rem) {
                dst1[j] = bfloat(grain_fp8_e4m3_finite_to_float(W_packed[w_off + j]) * sc);
            } else {
                dst1[j] = bfloat(0.0f);
            }
        }
    } else {
        GRAIN_UNROLL_FULL
        for (uint j = 0u; j < 8u; ++j) {
            dst4[j] = bfloat4(bfloat(0.0f));
        }
    }
}

template <bool FusedW13>
GRAIN_INLINE void moe_zero_skipped_slots(
    device const uint* sorted_token_slots,
    device const uint* expert_offsets,
    device bfloat* C_out,
    uint n0,
    uint tid,
    constant GrainMoeGroupedNaxParams& p)
{
    const uint total_slots = p.M * p.top_k;
    const uint total_valid = expert_offsets[p.num_experts];
    if (total_valid >= total_slots) {
        return;
    }
    const uint col_start = FusedW13 ? (n0 >> 1u) : n0;
    const uint col_limit = FusedW13 ? (p.N >> 1u) : p.N;
    const uint col_width = FusedW13 ? 32u : 64u;
    const bool write_sorted = (p.a_indexed_by_token == 3u);
    for (uint idx = total_valid; idx < total_slots; ++idx) {
        const uint out_row = write_sorted ? idx : sorted_token_slots[idx];
        if (tid < col_width && (col_start + tid) < col_limit) {
            C_out[grain_offset_2d(out_row, p.c_stride, col_start + tid)] = bfloat(0.0f);
        }
    }
}

// ===========================================================================
// Ultra-Clean 16 KiB Single-Path Presorted Device-A NAX Core (TM in {32, 64})
// ===========================================================================
//
// Matches nvfp4_w4a16.metal & gemm_mxfp8_w8a16_nax.metal 1:1:
//   - Strictly 16 KiB TG SRAM (double-buffered tg_B0/tg_B1, ZERO tg_A!)
//   - Streams contiguous pre-sorted A_sorted[m_start .. m_start + m_count) directly from L1
//   - 1 barrier per K-step, 2x unrolled double-buffer ping-pong
//   - Supports BOTH write-sorted (a_indexed_by_token == 3, zero gather for w2!)
//     and write-scattered (a_indexed_by_token == 2, C_out[slot])!
template <int TM, bool IsMxfp8, bool FusedW13>
GRAIN_INLINE void moe_grouped_run_clean(
    device bfloat* A_sorted,
    device const uchar* W_packed,
    device const uchar* W_scales,
    float s2_even,
    float s2_odd,
    uint e,
    uint n0,
    uint m_start,
    uint m_count,
    threadgroup bfloat* tg_B_pool, // [2 * 64 * 64] = 16 KiB
    device const uint* sorted_token_slots,
    device bfloat* C_out,
    constant GrainMoeGroupedNaxParams& p,
    uint tid)
{
    constexpr auto desc = matmul2d_descriptor(
        TM, 64, 64,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto A_t = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        A_sorted + ulong(m_start) * ulong(p.a_stride),
        dextents<int32_t, 2>(int(p.K), int(m_count)),
        array<int32_t, 2>{1, int(p.a_stride)});

    threadgroup bfloat* tg_B0 = tg_B_pool;
    threadgroup bfloat* tg_B1 = tg_B_pool + 4096u;
    auto tB0 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_B0, dextents<int32_t, 2>(64, 64));
    auto tB1 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_B1, dextents<int32_t, 2>(64, 64));

    const uint b_row_bytes = p.b_stride >> 1u;
    const ulong expert_base_row = ulong(e) * ulong(p.N);
    const uint full_steps = p.K / 64u;
    const bool has_k_tail = (full_steps * 64u) < p.K;
    const bool full_n = (n0 + 64u) <= p.N;
    const bool safe_static_m = (m_start + uint(TM)) <= (p.M * p.top_k);

    auto A_t_full = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        A_sorted + ulong(m_start) * ulong(p.a_stride),
        dextents<int32_t, 2>(int(p.K), TM),
        array<int32_t, 2>{1, int(p.a_stride)});

    auto sA_init = A_t_full.template slice<64, TM>(0, 0);
    auto cAcc = op.template get_destination_cooperative_tensor<decltype(sA_init), decltype(tB0), float>();
    GRAIN_UNROLL_FULL
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (grain_ct_valid(cAcc, i)) {
            cAcc[i] = 0.0f;
        }
    }

    if (full_n && safe_static_m && full_steps >= 2u) {
        if constexpr (IsMxfp8) {
            moe_stage_mxfp8_b_tile<true>(tg_B0, W_packed, W_scales, expert_base_row, n0, 0u, tid, p);
        } else {
            moe_stage_nvfp4_b_tile<true>(tg_B0, W_packed, W_scales, expert_base_row, n0, 0u, tid, b_row_bytes, p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint step = 0u;
        const uint pair_end = full_steps & ~1u;
        for (; step < pair_end; step += 2u) {
            const uint k0 = step * 64u;
            const uint k1 = k0 + 64u;
            const uint k2 = k1 + 64u;

            // Software DRAM prefetch for k1 overlapped directly with op.run(k0)!
            if constexpr (IsMxfp8) {
                MoeMxfp8Prefetch pf1 = moe_load_mxfp8_b_tile<true>(W_packed, W_scales, expert_base_row, n0, k1, tid, p);
                auto sA_even = A_t_full.template slice<64, TM>(int(k0), 0);
                op.run(sA_even, tB0, cAcc);
                moe_unpack_mxfp8_b_tile(tg_B1, pf1, tid);
            } else {
                MoeNvfp4Prefetch pf1 = moe_load_nvfp4_b_tile<true>(W_packed, W_scales, expert_base_row, n0, k1, tid, b_row_bytes, p);
                auto sA_even = A_t_full.template slice<64, TM>(int(k0), 0);
                op.run(sA_even, tB0, cAcc);
                moe_unpack_nvfp4_b_tile(tg_B1, pf1, tid);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (step + 2u < full_steps) {
                if constexpr (IsMxfp8) {
                    MoeMxfp8Prefetch pf2 = moe_load_mxfp8_b_tile<true>(W_packed, W_scales, expert_base_row, n0, k2, tid, p);
                    auto sA_odd = A_t_full.template slice<64, TM>(int(k1), 0);
                    op.run(sA_odd, tB1, cAcc);
                    moe_unpack_mxfp8_b_tile(tg_B0, pf2, tid);
                } else {
                    MoeNvfp4Prefetch pf2 = moe_load_nvfp4_b_tile<true>(W_packed, W_scales, expert_base_row, n0, k2, tid, b_row_bytes, p);
                    auto sA_odd = A_t_full.template slice<64, TM>(int(k1), 0);
                    op.run(sA_odd, tB1, cAcc);
                    moe_unpack_nvfp4_b_tile(tg_B0, pf2, tid);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                auto sA_odd = A_t_full.template slice<64, TM>(int(k1), 0);
                op.run(sA_odd, tB1, cAcc);
                if (has_k_tail) {
                    if constexpr (IsMxfp8) {
                        moe_stage_mxfp8_b_tile<false>(tg_B0, W_packed, W_scales, expert_base_row, n0, k2, tid, p);
                    } else {
                        moe_stage_nvfp4_b_tile<false>(tg_B0, W_packed, W_scales, expert_base_row, n0, k2, tid, b_row_bytes, p);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        if (step < full_steps) {
            const uint k_last = step * 64u;
            auto sA_last = A_t_full.template slice<64, TM>(int(k_last), 0);
            op.run(sA_last, tB0, cAcc);
            if (has_k_tail) {
                if constexpr (IsMxfp8) {
                    moe_stage_mxfp8_b_tile<false>(tg_B1, W_packed, W_scales, expert_base_row, n0, k_last + 64u, tid, p);
                } else {
                    moe_stage_nvfp4_b_tile<false>(tg_B1, W_packed, W_scales, expert_base_row, n0, k_last + 64u, tid, b_row_bytes, p);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto sA_tail = A_t.slice(int(k_last + 64u), 0);
                op.run(sA_tail, tB1, cAcc);
            }
        } else if (has_k_tail) {
            auto sA_tail = A_t.slice(int(full_steps * 64u), 0);
            op.run(sA_tail, tB0, cAcc);
        }
    } else {
        const uint num_steps = grain_div_ceil_u32(p.K, 64u);
        if (num_steps == 0u) return;
        if constexpr (IsMxfp8) {
            moe_stage_mxfp8_b_tile<false>(tg_B0, W_packed, W_scales, expert_base_row, n0, 0u, tid, p);
        } else {
            moe_stage_nvfp4_b_tile<false>(tg_B0, W_packed, W_scales, expert_base_row, n0, 0u, tid, b_row_bytes, p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint step = 0u; step < num_steps; ++step) {
            const uint cur = step & 1u;
            const uint k_cur = step * 64u;
            const uint next_step = step + 1u;
            auto sA = A_t.slice(int(k_cur), 0);
            if (cur == 0u) op.run(sA, tB0, cAcc);
            else           op.run(sA, tB1, cAcc);
            if (next_step < num_steps) {
                threadgroup bfloat* next_B = (cur == 0u) ? tg_B1 : tg_B0;
                if constexpr (IsMxfp8) {
                    moe_stage_mxfp8_b_tile<false>(next_B, W_packed, W_scales, expert_base_row, n0, next_step * 64u, tid, p);
                } else {
                    moe_stage_nvfp4_b_tile<false>(next_B, W_packed, W_scales, expert_base_row, n0, next_step * 64u, tid, b_row_bytes, p);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    const bool write_sorted = (p.a_indexed_by_token == 3u);
    if constexpr (FusedW13) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* tg_C = reinterpret_cast<threadgroup float*>(tg_B_pool);
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                const auto idx = cAcc.get_multidimensional_index(i);
                tg_C[uint(idx[1]) * 64u + uint(idx[0])] = cAcc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint pair_base = n0 >> 1u;
        const uint I_dim = p.N >> 1u;
        const uint total_pairs = m_count * 32u;
        for (uint idx = tid; idx < total_pairs; idx += 128u) {
            const uint lm = idx >> 5u;
            const uint pair = idx & 31u;
            const uint out_col = pair_base + pair;
            if (out_col < I_dim) {
                const uint out_row = write_sorted ? (m_start + lm) : sorted_token_slots[m_start + lm];
                const float g = tg_C[lm * 64u + (pair << 1u)] * s2_even;
                const float u = tg_C[lm * 64u + (pair << 1u) + 1u] * s2_odd;
                float val = 0.0f;
                if (p.act_mode == 2u) {
                    const float sig_g = moe_grouped_sigmoid_f32(g);
                    const float g_cap = (p.gate_softcap > 0.0f)
                        ? (p.gate_softcap * moe_grouped_clamp_tanh(g / p.gate_softcap))
                        : g;
                    const float u_cap = (p.up_softcap > 0.0f)
                        ? (p.up_softcap * moe_grouped_clamp_tanh(u / p.up_softcap))
                        : u;
                    val = (g_cap * sig_g) * u_cap;
                } else {
                    val = (g * moe_grouped_sigmoid_f32(g)) * u;
                }
                C_out[grain_offset_2d(out_row, p.c_stride, out_col)] = bfloat(val);
            }
        }
    } else {
        const uint half_N = p.N >> 1u;
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                const auto idx = cAcc.get_multidimensional_index(i);
                const uint ln = uint(idx[0]);
                const uint lm = uint(idx[1]);
                const uint gn = n0 + ln;
                if (lm < m_count && gn < p.N) {
                    float s2 = s2_even;
                    if constexpr (!IsMxfp8) {
                        if (p.s2_per_half == 1u) {
                            s2 = ((gn & 1u) != 0u) ? s2_odd : s2_even;
                        } else if (p.s2_per_half == 2u) {
                            s2 = (gn >= half_N) ? s2_odd : s2_even;
                        }
                    }
                    const uint out_row = write_sorted ? (m_start + lm) : sorted_token_slots[m_start + lm];
                    C_out[grain_offset_2d(out_row, p.c_stride, gn)] = bfloat(cAcc[i] * s2);
                }
            }
        }
    }
}

// ===========================================================================
// 2 & 3. Grouped NAX NVFP4 MoE GEMM (16 KiB TG SRAM, TM=16/32/64 variants)
// ===========================================================================
//
// Expects A_sorted [M * top_k, a_stride] produced by moe_gather_sorted_a_bf16
// (or directly from w13 with a_indexed_by_token == 3 for w2!).
//   - a_indexed_by_token == 3: write contiguous sorted C_out[m_start + lm]
//   - a_indexed_by_token != 3: scatter C_out[sorted_token_slots[m_start + lm]]
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(N, 64), max_tiles, 1)
//   threadsPerThreadgroup = (128, 1, 1) (requiredThreadsPerThreadgroup = 128)
template <int TM, bool FusedW13>
[[kernel]] void moe_nvfp4_w4a16_grouped_nax_impl(
    device bfloat* A_sorted              [[buffer(0)]],
    device const uchar* W_packed         [[buffer(1)]],
    device const uchar* W_scales         [[buffer(2)]],
    device const float* W_s2             [[buffer(3)]],
    device const uint* sorted_token_slots[[buffer(4)]],
    device const uint* expert_offsets    [[buffer(5)]],
    device const uint* tile_expert_id    [[buffer(6)]],
    device const uint* tile_m_start      [[buffer(7)]],
    device const uint* tile_m_count      [[buffer(8)]],
    device const uint* num_active_tiles  [[buffer(9)]],
    device bfloat* C_out                 [[buffer(10)]],
    constant GrainMoeGroupedNaxParams& p [[buffer(11)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]])
{
    const uint n0 = tgid.x * 64u;
    const uint tile_idx = tgid.y;
    if (n0 >= p.N) {
        return;
    }

    if (tile_idx == 0u) {
        moe_zero_skipped_slots<FusedW13>(sorted_token_slots, expert_offsets, C_out, n0, tid, p);
    }

    const uint active_tiles = num_active_tiles[0];
    if (tile_idx >= active_tiles) {
        return;
    }

    const uint e = tile_expert_id[tile_idx];
    const uint m_start = tile_m_start[tile_idx];
    const uint m_count = min(tile_m_count[tile_idx], uint(TM));
    if (e >= p.num_experts || m_count == 0u) {
        return;
    }

    float s2_even = 1.0f;
    float s2_odd = 1.0f;
    if (p.s2_per_half != 0u) {
        s2_even = W_s2[e * 2u];
        s2_odd = W_s2[e * 2u + 1u];
    } else {
        s2_even = W_s2[e];
        s2_odd = s2_even;
    }

    threadgroup bfloat tg_B_pool[2 * 64 * 64]; // strictly 16 KiB!
    moe_grouped_run_clean<TM, false, FusedW13>(
        A_sorted, W_packed, W_scales, s2_even, s2_odd, e, n0, m_start, m_count,
        tg_B_pool, sorted_token_slots, C_out, p, tid);
}

template [[host_name("moe_nvfp4_w4a16_grouped_nax_bf16")]]
kernel void moe_nvfp4_w4a16_grouped_nax_impl<64, false>(
    device bfloat*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device const uint*, device const uint*, device const uint*,
    device const uint*, device const uint*, device bfloat*,
    constant GrainMoeGroupedNaxParams&, uint2, uint);

template [[host_name("moe_nvfp4_w4a16_grouped_nax_w13_swiglu_bf16")]]
kernel void moe_nvfp4_w4a16_grouped_nax_impl<64, true>(
    device bfloat*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device const uint*, device const uint*, device const uint*,
    device const uint*, device const uint*, device bfloat*,
    constant GrainMoeGroupedNaxParams&, uint2, uint);

template [[host_name("moe_nvfp4_w4a16_grouped_nax_tm32_bf16")]]
kernel void moe_nvfp4_w4a16_grouped_nax_impl<32, false>(
    device bfloat*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device const uint*, device const uint*, device const uint*,
    device const uint*, device const uint*, device bfloat*,
    constant GrainMoeGroupedNaxParams&, uint2, uint);

template [[host_name("moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm32_bf16")]]
kernel void moe_nvfp4_w4a16_grouped_nax_impl<32, true>(
    device bfloat*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device const uint*, device const uint*, device const uint*,
    device const uint*, device const uint*, device bfloat*,
    constant GrainMoeGroupedNaxParams&, uint2, uint);

template [[host_name("moe_nvfp4_w4a16_grouped_nax_tm16_bf16")]]
kernel void moe_nvfp4_w4a16_grouped_nax_impl<16, false>(
    device bfloat*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device const uint*, device const uint*, device const uint*,
    device const uint*, device const uint*, device bfloat*,
    constant GrainMoeGroupedNaxParams&, uint2, uint);

template [[host_name("moe_nvfp4_w4a16_grouped_nax_w13_swiglu_tm16_bf16")]]
kernel void moe_nvfp4_w4a16_grouped_nax_impl<16, true>(
    device bfloat*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device const uint*, device const uint*, device const uint*,
    device const uint*, device const uint*, device bfloat*,
    constant GrainMoeGroupedNaxParams&, uint2, uint);

// ===========================================================================
// 4. moe_mxfp8_w8a16_grouped_nax_bf16: Grouped NAX MXFP8 W8A16 MoE Prefill
//    (16 KiB TG SRAM; supports plain w2 & fused w13 SwiGLU/SiTU)
// ===========================================================================
template <int TM, bool FusedW13>
[[kernel]] void moe_mxfp8_w8a16_grouped_nax_impl(
    device bfloat* A_sorted              [[buffer(0)]],
    device const uchar* W_packed         [[buffer(1)]],
    device const uchar* W_scales         [[buffer(2)]],
    device const uint* sorted_token_slots[[buffer(3)]],
    device const uint* expert_offsets    [[buffer(4)]],
    device const uint* tile_expert_id    [[buffer(5)]],
    device const uint* tile_m_start      [[buffer(6)]],
    device const uint* tile_m_count      [[buffer(7)]],
    device const uint* num_active_tiles  [[buffer(8)]],
    device bfloat* C_out                 [[buffer(9)]],
    constant GrainMoeGroupedNaxParams& p [[buffer(10)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]])
{
    const uint n0 = tgid.x * 64u;
    const uint tile_idx = tgid.y;
    if (n0 >= p.N) {
        return;
    }

    if (tile_idx == 0u) {
        moe_zero_skipped_slots<FusedW13>(sorted_token_slots, expert_offsets, C_out, n0, tid, p);
    }

    const uint active_tiles = num_active_tiles[0];
    if (tile_idx >= active_tiles) {
        return;
    }

    const uint e = tile_expert_id[tile_idx];
    const uint m_start = tile_m_start[tile_idx];
    const uint m_count = min(tile_m_count[tile_idx], uint(TM));
    if (e >= p.num_experts || m_count == 0u) {
        return;
    }

    threadgroup bfloat tg_B_pool[2 * 64 * 64]; // strictly 16 KiB!
    moe_grouped_run_clean<TM, true, FusedW13>(
        A_sorted, W_packed, W_scales, 1.0f, 1.0f, e, n0, m_start, m_count,
        tg_B_pool, sorted_token_slots, C_out, p, tid);
}

template [[host_name("moe_mxfp8_w8a16_grouped_nax_bf16")]]
kernel void moe_mxfp8_w8a16_grouped_nax_impl<64, false>(
    device bfloat*, device const uchar*, device const uchar*,
    device const uint*, device const uint*, device const uint*, device const uint*,
    device const uint*, device const uint*, device bfloat*,
    constant GrainMoeGroupedNaxParams&, uint2, uint);

template [[host_name("moe_mxfp8_w8a16_grouped_nax_w13_swiglu_bf16")]]
kernel void moe_mxfp8_w8a16_grouped_nax_impl<64, true>(
    device bfloat*, device const uchar*, device const uchar*,
    device const uint*, device const uint*, device const uint*, device const uint*,
    device const uint*, device const uint*, device bfloat*,
    constant GrainMoeGroupedNaxParams&, uint2, uint);

// ===========================================================================
// 5. moe_weighted_scatter_reduce_bf16: Weighted (or unweighted) reduction of
//    [M * top_k, H] expert outputs into [M, H] BF16, skipping expert_id < 0.
// ===========================================================================
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(H, 256), M, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void moe_weighted_scatter_reduce_bf16(
    device const bfloat* expert_out      [[buffer(0)]], // [M * top_k, a_stride]
    device const int* topk_ids           [[buffer(1)]], // [M * top_k]
    device const float* topk_weights     [[buffer(2)]], // [M * top_k]
    device bfloat* out                   [[buffer(3)]], // [M, c_stride]
    constant GrainMoeGroupedNaxParams& p [[buffer(4)]],
    uint2 gid                            [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint m = gid.y;
    if (m >= p.M || h >= p.N) {
        return;
    }

    float acc = 0.0f;
    const uint base_slot = m * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        const uint slot = base_slot + k;
        const int eid = topk_ids[slot];
        if (eid >= 0 && uint(eid) < p.num_experts) {
            const float v = float(expert_out[grain_offset_2d(slot, p.a_stride, h)]);
            if (p.act_mode == 0u) {
                acc = fma(v, topk_weights[slot], acc);
            } else {
                acc += v;
            }
        }
    }
    out[grain_offset_2d(m, p.c_stride, h)] = bfloat(acc);
}
