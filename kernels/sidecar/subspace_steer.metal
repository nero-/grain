#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/hybrid_sidecar.h"

using namespace metal;

// jmni-cortex / WARMIND DUO Runtime Subspace Steering Sidecar Kernels (report.md §4.1–§4.3):
//
// Supports all Flare/jmni-cortex/WARMIND projective steering schemas in FP32 accumulation:
//   - qwen_rank2 (`rank=2`, `has_read_basis=0`, `has_row_gain=0`, scalar uncapped `strength >= 0`, e.g. 4.6)
//   - deepseek_rank1 (`rank=1`, `has_read_basis=0`, `has_row_gain=1`, scalar uncapped `strength >= 0`)
//   - Hyperflare schema-v2 oblique (`rank in {1,2,3}`, `has_read_basis=1`, `per_rank_strength in {0,1}`)
//
// CRITICAL SIDECAR LAWS:
// 1. BIT-EXACT `s == 0.0f` IDENTITY COPY: When `lane_scales[m] == 0.0f`, `subspace_steer_bf16`
//    copies raw `ushort` bits directly from `x_in` to `y_out` with ZERO floating-point math
//    (`max_abs_delta == 0.0`), and `subspace_steer_residual_rmsnorm_bf16` skips all steering
//    dot products and executes exact `residual_rmsnorm_bf16` arithmetic.
// 2. UNCAPPED FINITE NONNEGATIVE `strength >= 0`: Never clamps `strength` (supports `orth4c`
//    overshoot up to ~4.6 and beyond).
// 3. PER-LANE `lane_scales[M]`: Concurrent batching of `s = 0.0` (unsteered) and `s = 1.0`
//    (steered) requests in the same batch with zero drain stalls.
// 4. FUSED EPILOGUE (`subspace_steer_residual_rmsnorm_bf16`): Single 256-thread TG dispatch
//    fusing steering + residual-add + RMSNorm with zero extra DRAM round-trips for `y_steered`.

// Standalone Subspace Steering Kernel (BF16 I/O, FP32 accumulation).
// Dispatch:
//   threadgroupsPerGrid   = (M, 1, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void subspace_steer_bf16(
    device const bfloat* x_in                 [[buffer(0)]],
    device const bfloat* read_in              [[buffer(1)]],
    device const float* basis                 [[buffer(2)]],
    device const float* read_basis            [[buffer(3)]],
    device const float* strength              [[buffer(4)]],
    device const bfloat* row_gain             [[buffer(5)]],
    device const float* lane_scales           [[buffer(6)]],
    device bfloat* y_out                      [[buffer(7)]],
    constant GrainSubspaceSteerParams& p      [[buffer(8)]],
    uint tgid                                 [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]],
    uint simd_id                              [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]])
{
    const uint row = tgid;
    if (row >= p.M || p.H == 0u) {
        return;
    }

    const uint H = p.H;
    const ulong x_base = grain_offset_2d(row, p.in_stride, 0u);
    const ulong y_base = grain_offset_2d(row, p.out_stride, 0u);
    const float s = lane_scales[row];

    // BIT-EXACT s == 0.0f fast path: raw uint16 copy, ZERO FP ops, ZERO barriers!
    if (s == 0.0f) {
        const device ushort* src_u16 = reinterpret_cast<device const ushort*>(x_in + x_base);
        device ushort* dst_u16 = reinterpret_cast<device ushort*>(y_out + y_base);
        const uint vec_H = H & ~3u;
        if (((x_base & 3ull) == 0ull) && ((y_base & 3ull) == 0ull) && vec_H > 0u) {
            const device ushort4* src4 = reinterpret_cast<device const ushort4*>(src_u16);
            device ushort4* dst4 = reinterpret_cast<device ushort4*>(dst_u16);
            const uint nvec = vec_H >> 2u;
            for (uint v = tid; v < nvec; v += 256u) {
                dst4[v] = src4[v];
            }
            for (uint h = vec_H + tid; h < H; h += 256u) {
                dst_u16[h] = src_u16[h];
            }
        } else {
            for (uint h = tid; h < H; h += 256u) {
                dst_u16[h] = src_u16[h];
            }
        }
        return;
    }

    const uint R = min(p.rank, 3u);
    threadgroup float tg_red[3][8];
    threadgroup float tg_coeff[3];

    // Register-resident single-read fast path for symmetric rank <= 2, aligned H <= 2048
    // (exact Qwen4-35B-A3B H=2048 qwen_rank2 geometry!).
    if (p.has_read_basis == 0u && R > 0u && R <= 2u && H <= 2048u &&
        ((H & 3u) == 0u) && ((x_base & 3ull) == 0ull) && ((y_base & 3ull) == 0ull)) {
        const uint nvec = H >> 2u;
        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x_in + x_base);
        device bfloat4* y4 = reinterpret_cast<device bfloat4*>(y_out + y_base);
        const device float4* b0_4 = reinterpret_cast<device const float4*>(basis);
        const device float4* b1_4 = reinterpret_cast<device const float4*>(basis + ulong(H));

        float4 xv[2] = {float4(0.0f), float4(0.0f)};
        float4 b0v[2] = {float4(0.0f), float4(0.0f)};
        float4 b1v[2] = {float4(0.0f), float4(0.0f)};
        float p0 = 0.0f;
        float p1 = 0.0f;

        GRAIN_UNROLL_FULL
        for (uint it = 0u; it < 2u; ++it) {
            const uint v = tid + it * 256u;
            if (v < nvec) {
                xv[it] = float4(x4[v]);
                b0v[it] = b0_4[v];
                p0 += dot(xv[it], b0v[it]);
                if (R == 2u) {
                    b1v[it] = b1_4[v];
                    p1 += dot(xv[it], b1v[it]);
                }
            }
        }

        const float sg0 = simd_sum(p0);
        const float sg1 = (R == 2u) ? simd_sum(p1) : 0.0f;
        if (lane == 0u) {
            tg_red[0][simd_id] = sg0;
            if (R == 2u) tg_red[1][simd_id] = sg1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            const float tot0 = simd_sum((lane < 8u) ? tg_red[0][lane] : 0.0f);
            const float tot1 = (R == 2u) ? simd_sum((lane < 8u) ? tg_red[1][lane] : 0.0f) : 0.0f;
            if (lane == 0u) {
                const float st0 = strength[0];
                const float st1 = (p.per_rank_strength != 0u) ? strength[1] : st0;
                tg_coeff[0] = s * st0 * tot0;
                tg_coeff[1] = (R == 2u) ? (s * st1 * tot1) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float c0 = tg_coeff[0];
        const float c1 = tg_coeff[1];
        const device bfloat4* g4 = reinterpret_cast<device const bfloat4*>(row_gain);

        GRAIN_UNROLL_FULL
        for (uint it = 0u; it < 2u; ++it) {
            const uint v = tid + it * 256u;
            if (v < nvec) {
                float4 y = fma(float4(-c0), b0v[it], xv[it]);
                if (R == 2u) {
                    y = fma(float4(-c1), b1v[it], y);
                }
                if (p.has_row_gain != 0u) {
                    const float4 gf = float4(g4[v]);
                    y *= (float4(1.0f) + float4(s) * (gf - float4(1.0f)));
                }
                y4[v] = bfloat4(y);
            }
        }
        return;
    }

    // General path: supports rank in {0,1,2,3}, oblique read_basis (D_read != H),
    // arbitrary H (including > 2048 and H % 4 != 0), unaligned strides, and row_gain.
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
    if (R > 0u) {
        const uint D = (p.has_read_basis != 0u) ? p.D_read : H;
        const ulong r_base = (p.has_read_basis != 0u)
            ? grain_offset_2d(row, p.read_stride, 0u)
            : x_base;
        const device bfloat* read_src = (p.has_read_basis != 0u) ? (read_in + r_base) : (x_in + x_base);
        const device float* B_read = (p.has_read_basis != 0u) ? read_basis : basis;

        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f;
        if (((r_base & 3ull) == 0ull) && ((D & 3u) == 0u) && D > 0u) {
            const uint nvec = D >> 2u;
            const device bfloat4* src4 = reinterpret_cast<device const bfloat4*>(read_src);
            const device float4* br0 = reinterpret_cast<device const float4*>(B_read);
            const device float4* br1 = reinterpret_cast<device const float4*>(B_read + ulong(D));
            const device float4* br2 = reinterpret_cast<device const float4*>(B_read + 2ull * ulong(D));
            for (uint v = tid; v < nvec; v += 256u) {
                const float4 xv = float4(src4[v]);
                p0 += dot(xv, br0[v]);
                if (R >= 2u) p1 += dot(xv, br1[v]);
                if (R >= 3u) p2 += dot(xv, br2[v]);
            }
        } else {
            for (uint d = tid; d < D; d += 256u) {
                const float xv = float(read_src[d]);
                p0 = fma(xv, B_read[d], p0);
                if (R >= 2u) p1 = fma(xv, B_read[ulong(D) + d], p1);
                if (R >= 3u) p2 = fma(xv, B_read[2ull * ulong(D) + d], p2);
            }
        }

        const float sg0 = simd_sum(p0);
        const float sg1 = (R >= 2u) ? simd_sum(p1) : 0.0f;
        const float sg2 = (R >= 3u) ? simd_sum(p2) : 0.0f;
        if (lane == 0u) {
            tg_red[0][simd_id] = sg0;
            if (R >= 2u) tg_red[1][simd_id] = sg1;
            if (R >= 3u) tg_red[2][simd_id] = sg2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            const float tot0 = simd_sum((lane < 8u) ? tg_red[0][lane] : 0.0f);
            const float tot1 = (R >= 2u) ? simd_sum((lane < 8u) ? tg_red[1][lane] : 0.0f) : 0.0f;
            const float tot2 = (R >= 3u) ? simd_sum((lane < 8u) ? tg_red[2][lane] : 0.0f) : 0.0f;
            if (lane == 0u) {
                const float st0 = strength[0];
                const float st1 = (p.per_rank_strength != 0u) ? strength[1] : st0;
                const float st2 = (p.per_rank_strength != 0u) ? strength[2] : st0;
                tg_coeff[0] = s * st0 * tot0;
                tg_coeff[1] = (R >= 2u) ? (s * st1 * tot1) : 0.0f;
                tg_coeff[2] = (R >= 3u) ? (s * st2 * tot2) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c0 = tg_coeff[0];
        c1 = tg_coeff[1];
        c2 = tg_coeff[2];
    }

    if (((x_base & 3ull) == 0ull) && ((y_base & 3ull) == 0ull) && ((H & 3u) == 0u)) {
        const uint nvec = H >> 2u;
        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x_in + x_base);
        device bfloat4* y4 = reinterpret_cast<device bfloat4*>(y_out + y_base);
        const device float4* b0 = reinterpret_cast<device const float4*>(basis);
        const device float4* b1 = reinterpret_cast<device const float4*>(basis + ulong(H));
        const device float4* b2 = reinterpret_cast<device const float4*>(basis + 2ull * ulong(H));
        const device bfloat4* g4 = reinterpret_cast<device const bfloat4*>(row_gain);
        for (uint v = tid; v < nvec; v += 256u) {
            float4 y = float4(x4[v]);
            if (R >= 1u) y = fma(float4(-c0), b0[v], y);
            if (R >= 2u) y = fma(float4(-c1), b1[v], y);
            if (R >= 3u) y = fma(float4(-c2), b2[v], y);
            if (p.has_row_gain != 0u) {
                const float4 gf = float4(g4[v]);
                y *= (float4(1.0f) + float4(s) * (gf - float4(1.0f)));
            }
            y4[v] = bfloat4(y);
        }
    } else {
        for (uint h = tid; h < H; h += 256u) {
            float y = float(x_in[x_base + h]);
            if (R >= 1u) y = fma(-c0, basis[h], y);
            if (R >= 2u) y = fma(-c1, basis[ulong(H) + h], y);
            if (R >= 3u) y = fma(-c2, basis[2ull * ulong(H) + h], y);
            if (p.has_row_gain != 0u) {
                y *= (1.0f + s * (float(row_gain[h]) - 1.0f));
            }
            y_out[y_base + h] = bfloat(y);
        }
    }
}

// Fused Subspace Steering + Residual-Add + RMSNorm Epilogue (< 0.5% decode overhead!):
//   y_steered      = steer(x_in)   (skipped completely when lane_scales[m] == 0.0f)
//   residual[m, h] = bfloat(float(residual[m, h]) + y_steered)
//   norm_out[m, h] = bfloat(float(residual[m, h]) * inv_rms * norm_weight[h])
//
// Dispatch:
//   threadgroupsPerGrid   = (M, 1, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void subspace_steer_residual_rmsnorm_bf16(
    device const bfloat* x_in                 [[buffer(0)]],
    device const bfloat* read_in              [[buffer(1)]],
    device const float* basis                 [[buffer(2)]],
    device const float* read_basis            [[buffer(3)]],
    device const float* strength              [[buffer(4)]],
    device const bfloat* row_gain             [[buffer(5)]],
    device const float* lane_scales           [[buffer(6)]],
    device bfloat* residual                   [[buffer(7)]],
    device const float* norm_weight           [[buffer(8)]],
    device bfloat* norm_out                   [[buffer(9)]],
    constant GrainSubspaceSteerParams& p      [[buffer(10)]],
    uint tgid                                 [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]],
    uint simd_id                              [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]])
{
    const uint row = tgid;
    if (row >= p.M || p.H == 0u) {
        return;
    }

    const uint H = p.H;
    const uint r_stride = (p.res_stride > 0u) ? p.res_stride : p.in_stride;
    const ulong x_base = grain_offset_2d(row, p.in_stride, 0u);
    const ulong res_base = grain_offset_2d(row, r_stride, 0u);
    const ulong y_base = grain_offset_2d(row, p.out_stride, 0u);
    const float s = lane_scales[row];

    threadgroup float tg_red[3][8];
    threadgroup float tg_coeff[3];

    // Fast path 1: s == 0.0f -> skip steering completely, exact residual_rmsnorm_bf16!
    if (s == 0.0f) {
        const uint vec_H = H & ~3u;
        const bool aligned4 = ((res_base & 3ull) == 0ull) && ((x_base & 3ull) == 0ull) &&
                              ((y_base & 3ull) == 0ull) && (vec_H > 0u);

        if (aligned4 && H <= 2048u && (H & 3u) == 0u) {
            const uint nvec = H >> 2u;
            device bfloat4* h4 = reinterpret_cast<device bfloat4*>(residual + res_base);
            const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x_in + x_base);
            const device float4* w4 = reinterpret_cast<device const float4*>(norm_weight);
            device bfloat4* y4 = reinterpret_cast<device bfloat4*>(norm_out + y_base);

            float4 hf_reg[2] = {float4(0.0f), float4(0.0f)};
            float partial = 0.0f;
            GRAIN_UNROLL_FULL
            for (uint it = 0u; it < 2u; ++it) {
                const uint v = tid + it * 256u;
                if (v < nvec) {
                    const bfloat4 sum_bf = bfloat4(float4(h4[v]) + float4(x4[v]));
                    h4[v] = sum_bf;
                    const float4 hf = float4(sum_bf);
                    hf_reg[it] = hf;
                    partial = fma(hf.x, hf.x, partial);
                    partial = fma(hf.y, hf.y, partial);
                    partial = fma(hf.z, hf.z, partial);
                    partial = fma(hf.w, hf.w, partial);
                }
            }

            const float sg_sum = simd_sum(partial);
            if (lane == 0u) tg_red[0][simd_id] = sg_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u) {
                const float total = simd_sum((lane < 8u) ? tg_red[0][lane] : 0.0f);
                if (lane == 0u) tg_coeff[0] = 1.0f / sqrt(total / float(H) + p.rms_eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_rms = tg_coeff[0];

            GRAIN_UNROLL_FULL
            for (uint it = 0u; it < 2u; ++it) {
                const uint v = tid + it * 256u;
                if (v < nvec) {
                    y4[v] = bfloat4(hf_reg[it] * inv_rms * w4[v]);
                }
            }
            return;
        }

        float partial = 0.0f;
        if (((res_base & 3ull) == 0ull) && ((x_base & 3ull) == 0ull) && vec_H > 0u) {
            device bfloat4* h4 = reinterpret_cast<device bfloat4*>(residual + res_base);
            const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x_in + x_base);
            const uint nvec = vec_H >> 2u;
            for (uint v = tid; v < nvec; v += 256u) {
                const bfloat4 sum_bf = bfloat4(float4(h4[v]) + float4(x4[v]));
                h4[v] = sum_bf;
                const float4 hf = float4(sum_bf);
                partial = fma(hf.x, hf.x, partial);
                partial = fma(hf.y, hf.y, partial);
                partial = fma(hf.z, hf.z, partial);
                partial = fma(hf.w, hf.w, partial);
            }
            for (uint i = vec_H + tid; i < H; i += 256u) {
                const bfloat sum_bf = bfloat(float(residual[res_base + i]) + float(x_in[x_base + i]));
                residual[res_base + i] = sum_bf;
                const float hf = float(sum_bf);
                partial = fma(hf, hf, partial);
            }
        } else {
            for (uint i = tid; i < H; i += 256u) {
                const bfloat sum_bf = bfloat(float(residual[res_base + i]) + float(x_in[x_base + i]));
                residual[res_base + i] = sum_bf;
                const float hf = float(sum_bf);
                partial = fma(hf, hf, partial);
            }
        }

        const float sg_sum = simd_sum(partial);
        if (lane == 0u) tg_red[0][simd_id] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float total = simd_sum((lane < 8u) ? tg_red[0][lane] : 0.0f);
            if (lane == 0u) tg_coeff[0] = 1.0f / sqrt(total / float(H) + p.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = tg_coeff[0];

        if (((res_base & 3ull) == 0ull) && ((y_base & 3ull) == 0ull) && vec_H > 0u) {
            const device bfloat4* h4 = reinterpret_cast<device const bfloat4*>(residual + res_base);
            const device float4* w4 = reinterpret_cast<device const float4*>(norm_weight);
            device bfloat4* y4 = reinterpret_cast<device bfloat4*>(norm_out + y_base);
            const uint nvec = vec_H >> 2u;
            for (uint v = tid; v < nvec; v += 256u) {
                y4[v] = bfloat4(float4(h4[v]) * inv_rms * w4[v]);
            }
            for (uint i = vec_H + tid; i < H; i += 256u) {
                norm_out[y_base + i] = bfloat(float(residual[res_base + i]) * inv_rms * norm_weight[i]);
            }
        } else {
            for (uint i = tid; i < H; i += 256u) {
                norm_out[y_base + i] = bfloat(float(residual[res_base + i]) * inv_rms * norm_weight[i]);
            }
        }
        return;
    }

    const uint R = min(p.rank, 3u);

    // Fast path 2: Register-resident single-DRAM-read fused epilogue for symmetric rank <= 2,
    // aligned H <= 2048 (Qwen4-35B-A3B H=2048 qwen_rank2 DUO target: zero second reads of
    // x_in, basis, or residual!).
    if (p.has_read_basis == 0u && R > 0u && R <= 2u && H <= 2048u &&
        ((H & 3u) == 0u) && ((x_base & 3ull) == 0ull) &&
        ((res_base & 3ull) == 0ull) && ((y_base & 3ull) == 0ull)) {
        const uint nvec = H >> 2u;
        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x_in + x_base);
        const device float4* b0_4 = reinterpret_cast<device const float4*>(basis);
        const device float4* b1_4 = reinterpret_cast<device const float4*>(basis + ulong(H));
        const device bfloat4* g4 = reinterpret_cast<device const bfloat4*>(row_gain);
        device bfloat4* h4 = reinterpret_cast<device bfloat4*>(residual + res_base);
        const device float4* w4 = reinterpret_cast<device const float4*>(norm_weight);
        device bfloat4* y4 = reinterpret_cast<device bfloat4*>(norm_out + y_base);

        float4 xv[2] = {float4(0.0f), float4(0.0f)};
        float4 b0v[2] = {float4(0.0f), float4(0.0f)};
        float4 b1v[2] = {float4(0.0f), float4(0.0f)};
        float p0 = 0.0f;
        float p1 = 0.0f;

        GRAIN_UNROLL_FULL
        for (uint it = 0u; it < 2u; ++it) {
            const uint v = tid + it * 256u;
            if (v < nvec) {
                xv[it] = float4(x4[v]);
                b0v[it] = b0_4[v];
                p0 += dot(xv[it], b0v[it]);
                if (R == 2u) {
                    b1v[it] = b1_4[v];
                    p1 += dot(xv[it], b1v[it]);
                }
            }
        }

        const float sg0 = simd_sum(p0);
        const float sg1 = (R == 2u) ? simd_sum(p1) : 0.0f;
        if (lane == 0u) {
            tg_red[0][simd_id] = sg0;
            if (R == 2u) tg_red[1][simd_id] = sg1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            const float tot0 = simd_sum((lane < 8u) ? tg_red[0][lane] : 0.0f);
            const float tot1 = (R == 2u) ? simd_sum((lane < 8u) ? tg_red[1][lane] : 0.0f) : 0.0f;
            if (lane == 0u) {
                const float st0 = strength[0];
                const float st1 = (p.per_rank_strength != 0u) ? strength[1] : st0;
                tg_coeff[0] = s * st0 * tot0;
                tg_coeff[1] = (R == 2u) ? (s * st1 * tot1) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float c0 = tg_coeff[0];
        const float c1 = tg_coeff[1];

        float4 hf_reg[2] = {float4(0.0f), float4(0.0f)};
        float sum_sq = 0.0f;
        GRAIN_UNROLL_FULL
        for (uint it = 0u; it < 2u; ++it) {
            const uint v = tid + it * 256u;
            if (v < nvec) {
                float4 steered = fma(float4(-c0), b0v[it], xv[it]);
                if (R == 2u) {
                    steered = fma(float4(-c1), b1v[it], steered);
                }
                if (p.has_row_gain != 0u) {
                    const float4 gf = float4(g4[v]);
                    steered *= (float4(1.0f) + float4(s) * (gf - float4(1.0f)));
                }
                const bfloat4 sum_bf = bfloat4(float4(h4[v]) + steered);
                h4[v] = sum_bf;
                const float4 hf = float4(sum_bf);
                hf_reg[it] = hf;
                sum_sq = fma(hf.x, hf.x, sum_sq);
                sum_sq = fma(hf.y, hf.y, sum_sq);
                sum_sq = fma(hf.z, hf.z, sum_sq);
                sum_sq = fma(hf.w, hf.w, sum_sq);
            }
        }

        const float sg_sq = simd_sum(sum_sq);
        if (lane == 0u) tg_red[0][simd_id] = sg_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float total = simd_sum((lane < 8u) ? tg_red[0][lane] : 0.0f);
            if (lane == 0u) tg_coeff[0] = 1.0f / sqrt(total / float(H) + p.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = tg_coeff[0];

        GRAIN_UNROLL_FULL
        for (uint it = 0u; it < 2u; ++it) {
            const uint v = tid + it * 256u;
            if (v < nvec) {
                y4[v] = bfloat4(hf_reg[it] * inv_rms * w4[v]);
            }
        }
        return;
    }

    // General active fused path: supports rank in {0,1,2,3}, oblique read_basis,
    // arbitrary H (including H > 2048 and H % 4 != 0), unaligned strides, and row_gain.
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
    if (R > 0u) {
        const uint D = (p.has_read_basis != 0u) ? p.D_read : H;
        const ulong r_base = (p.has_read_basis != 0u)
            ? grain_offset_2d(row, p.read_stride, 0u)
            : x_base;
        const device bfloat* read_src = (p.has_read_basis != 0u) ? (read_in + r_base) : (x_in + x_base);
        const device float* B_read = (p.has_read_basis != 0u) ? read_basis : basis;

        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f;
        if (((r_base & 3ull) == 0ull) && ((D & 3u) == 0u) && D > 0u) {
            const uint nvec = D >> 2u;
            const device bfloat4* src4 = reinterpret_cast<device const bfloat4*>(read_src);
            const device float4* br0 = reinterpret_cast<device const float4*>(B_read);
            const device float4* br1 = reinterpret_cast<device const float4*>(B_read + ulong(D));
            const device float4* br2 = reinterpret_cast<device const float4*>(B_read + 2ull * ulong(D));
            for (uint v = tid; v < nvec; v += 256u) {
                const float4 xv = float4(src4[v]);
                p0 += dot(xv, br0[v]);
                if (R >= 2u) p1 += dot(xv, br1[v]);
                if (R >= 3u) p2 += dot(xv, br2[v]);
            }
        } else {
            for (uint d = tid; d < D; d += 256u) {
                const float xv = float(read_src[d]);
                p0 = fma(xv, B_read[d], p0);
                if (R >= 2u) p1 = fma(xv, B_read[ulong(D) + d], p1);
                if (R >= 3u) p2 = fma(xv, B_read[2ull * ulong(D) + d], p2);
            }
        }

        const float sg0 = simd_sum(p0);
        const float sg1 = (R >= 2u) ? simd_sum(p1) : 0.0f;
        const float sg2 = (R >= 3u) ? simd_sum(p2) : 0.0f;
        if (lane == 0u) {
            tg_red[0][simd_id] = sg0;
            if (R >= 2u) tg_red[1][simd_id] = sg1;
            if (R >= 3u) tg_red[2][simd_id] = sg2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            const float tot0 = simd_sum((lane < 8u) ? tg_red[0][lane] : 0.0f);
            const float tot1 = (R >= 2u) ? simd_sum((lane < 8u) ? tg_red[1][lane] : 0.0f) : 0.0f;
            const float tot2 = (R >= 3u) ? simd_sum((lane < 8u) ? tg_red[2][lane] : 0.0f) : 0.0f;
            if (lane == 0u) {
                const float st0 = strength[0];
                const float st1 = (p.per_rank_strength != 0u) ? strength[1] : st0;
                const float st2 = (p.per_rank_strength != 0u) ? strength[2] : st0;
                tg_coeff[0] = s * st0 * tot0;
                tg_coeff[1] = (R >= 2u) ? (s * st1 * tot1) : 0.0f;
                tg_coeff[2] = (R >= 3u) ? (s * st2 * tot2) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c0 = tg_coeff[0];
        c1 = tg_coeff[1];
        c2 = tg_coeff[2];
    }

    float partial = 0.0f;
    if (((x_base & 3ull) == 0ull) && ((res_base & 3ull) == 0ull) && ((H & 3u) == 0u)) {
        const uint nvec = H >> 2u;
        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x_in + x_base);
        device bfloat4* h4 = reinterpret_cast<device bfloat4*>(residual + res_base);
        const device float4* b0 = reinterpret_cast<device const float4*>(basis);
        const device float4* b1 = reinterpret_cast<device const float4*>(basis + ulong(H));
        const device float4* b2 = reinterpret_cast<device const float4*>(basis + 2ull * ulong(H));
        const device bfloat4* g4 = reinterpret_cast<device const bfloat4*>(row_gain);
        for (uint v = tid; v < nvec; v += 256u) {
            float4 y = float4(x4[v]);
            if (R >= 1u) y = fma(float4(-c0), b0[v], y);
            if (R >= 2u) y = fma(float4(-c1), b1[v], y);
            if (R >= 3u) y = fma(float4(-c2), b2[v], y);
            if (p.has_row_gain != 0u) {
                const float4 gf = float4(g4[v]);
                y *= (float4(1.0f) + float4(s) * (gf - float4(1.0f)));
            }
            const bfloat4 sum_bf = bfloat4(float4(h4[v]) + y);
            h4[v] = sum_bf;
            const float4 hf = float4(sum_bf);
            partial = fma(hf.x, hf.x, partial);
            partial = fma(hf.y, hf.y, partial);
            partial = fma(hf.z, hf.z, partial);
            partial = fma(hf.w, hf.w, partial);
        }
    } else {
        for (uint h = tid; h < H; h += 256u) {
            float y = float(x_in[x_base + h]);
            if (R >= 1u) y = fma(-c0, basis[h], y);
            if (R >= 2u) y = fma(-c1, basis[ulong(H) + h], y);
            if (R >= 3u) y = fma(-c2, basis[2ull * ulong(H) + h], y);
            if (p.has_row_gain != 0u) {
                y *= (1.0f + s * (float(row_gain[h]) - 1.0f));
            }
            const bfloat sum_bf = bfloat(float(residual[res_base + h]) + y);
            residual[res_base + h] = sum_bf;
            const float hf = float(sum_bf);
            partial = fma(hf, hf, partial);
        }
    }

    const float sg_sq = simd_sum(partial);
    if (lane == 0u) tg_red[0][simd_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float total = simd_sum((lane < 8u) ? tg_red[0][lane] : 0.0f);
        if (lane == 0u) tg_coeff[0] = 1.0f / sqrt(total / float(H) + p.rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_coeff[0];

    const uint vec_H = H & ~3u;
    if (((res_base & 3ull) == 0ull) && ((y_base & 3ull) == 0ull) && vec_H > 0u) {
        const device bfloat4* h4 = reinterpret_cast<device const bfloat4*>(residual + res_base);
        const device float4* w4 = reinterpret_cast<device const float4*>(norm_weight);
        device bfloat4* y4 = reinterpret_cast<device bfloat4*>(norm_out + y_base);
        const uint nvec = vec_H >> 2u;
        for (uint v = tid; v < nvec; v += 256u) {
            y4[v] = bfloat4(float4(h4[v]) * inv_rms * w4[v]);
        }
        for (uint i = vec_H + tid; i < H; i += 256u) {
            norm_out[y_base + i] = bfloat(float(residual[res_base + i]) * inv_rms * norm_weight[i]);
        }
    } else {
        for (uint i = tid; i < H; i += 256u) {
            norm_out[y_base + i] = bfloat(float(residual[res_base + i]) * inv_rms * norm_weight[i]);
        }
    }
}
