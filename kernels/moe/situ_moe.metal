#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/m3_spec_loop.h"

using namespace metal;
using namespace mpp::tensor_ops;

GRAIN_INLINE float grain_situ_sigmoid_f32(float z) {
    if (z >= 0.0f) {
        const float e = exp(-z);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(z);
    return e / (1.0f + e);
}

// ===========================================================================
// 1. router_topk_bias_bf16: BF16 logits + learned gate.bias -> sigmoid/softmax top-k
// ===========================================================================
//
// Selects top-k largest biased logits (`float(logits[m, e]) + bias[e]`) with exact
// deterministic smaller-expert-ID tie-breaking.
//   - `p.use_sigmoid != 0`: w[k] = sigmoid(z[k]), optionally renormalized to sum 1.0
//   - `p.use_sigmoid == 0`: w[k] = softmax over selected top-k (renormalized)
//
// Dispatch:
//   threadgroupsPerGrid   = (M, 1, 1)
//   threadsPerThreadgroup = (128, 1, 1)
[[kernel]] void router_topk_bias_bf16(
    device const bfloat* logits       [[buffer(0)]], // [M, a_stride]
    device const float* router_bias   [[buffer(1)]], // [E] (used when has_router_bias != 0)
    device int* expert_ids            [[buffer(2)]], // [M, top_k]
    device float* expert_weights      [[buffer(3)]], // [M, top_k]
    constant GrainSituMoeParams& p    [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    const uint m = tgid;
    if (m >= p.M) {
        return;
    }

    const uint E = p.num_experts;
    const uint K_top = p.top_k;
    const uint stride = max(p.a_stride, E);
    const ulong row_base = grain_offset_2d(m, stride, 0u);
    const ulong out_base = ulong(m) * ulong(K_top);

    threadgroup float tg_sg_val[4];
    threadgroup uint  tg_sg_id[4];
    threadgroup int   tg_sel_ids[64];
    threadgroup float tg_sel_vals[64];

    for (uint k = 0u; k < K_top; ++k) {
        float best_val = -INFINITY;
        uint best_id = 0xFFFFFFFFu;

        for (uint e = tid; e < E; e += 128u) {
            bool already = false;
            for (uint j = 0u; j < k; ++j) {
                const int prev_id = (j < 64u) ? tg_sel_ids[j] : expert_ids[out_base + j];
                if (int(e) == prev_id) {
                    already = true;
                    break;
                }
            }
            if (already) {
                continue;
            }
            float v = float(logits[row_base + e]);
            if (p.has_router_bias != 0u) {
                v += router_bias[e];
            }
            if (best_id == 0xFFFFFFFFu || v > best_val || (v == best_val && e < best_id)) {
                best_val = v;
                best_id = e;
            }
        }

        const float sg_max = simd_max(best_val);
        const uint cand_id = (best_id != 0xFFFFFFFFu && best_val == sg_max) ? best_id : 0xFFFFFFFFu;
        const uint sg_best_id = simd_min(cand_id);

        if (lane == 0u) {
            tg_sg_val[simd_id] = (sg_best_id != 0xFFFFFFFFu) ? sg_max : -INFINITY;
            tg_sg_id[simd_id] = sg_best_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float win_val = -INFINITY;
            uint win_id = 0xFFFFFFFFu;
            GRAIN_UNROLL_FULL
            for (uint s = 0u; s < 4u; ++s) {
                const uint sid = tg_sg_id[s];
                const float sval = tg_sg_val[s];
                if (sid != 0xFFFFFFFFu) {
                    if (win_id == 0xFFFFFFFFu || sval > win_val || (sval == win_val && sid < win_id)) {
                        win_val = sval;
                        win_id = sid;
                    }
                }
            }
            const int chosen = (win_id != 0xFFFFFFFFu) ? int(win_id) : -1;
            expert_ids[out_base + k] = chosen;
            if (k < 64u) {
                tg_sel_ids[k] = chosen;
                tg_sel_vals[k] = win_val;
            } else {
                expert_weights[out_base + k] = win_val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (K_top == 0u || tid != 0u) {
        return;
    }

    if (p.use_sigmoid != 0u) {
        float w_sum = 0.0f;
        for (uint k = 0u; k < K_top; ++k) {
            const int chosen = (k < 64u) ? tg_sel_ids[k] : expert_ids[out_base + k];
            if (chosen < 0) {
                expert_weights[out_base + k] = 0.0f;
            } else {
                const float val = (k < 64u) ? tg_sel_vals[k] : expert_weights[out_base + k];
                const float w = grain_situ_sigmoid_f32(val);
                expert_weights[out_base + k] = w;
                w_sum += w;
            }
        }
        if (p.normalize_weights != 0u && w_sum > 0.0f) {
            const float inv = 1.0f / w_sum;
            for (uint k = 0u; k < K_top; ++k) {
                expert_weights[out_base + k] *= inv;
            }
        }
    } else {
        const float max_sel = (E > 0u) ? tg_sel_vals[0] : 0.0f;
        float w_sum = 0.0f;
        for (uint k = 0u; k < K_top; ++k) {
            const int chosen = (k < 64u) ? tg_sel_ids[k] : expert_ids[out_base + k];
            if (chosen < 0) {
                expert_weights[out_base + k] = 0.0f;
            } else {
                const float val = (k < 64u) ? tg_sel_vals[k] : expert_weights[out_base + k];
                const float w = exp(val - max_sel);
                expert_weights[out_base + k] = w;
                w_sum += w;
            }
        }
        if (p.normalize_weights != 0u && w_sum > 0.0f) {
            const float inv = 1.0f / w_sum;
            for (uint k = 0u; k < K_top; ++k) {
                expert_weights[out_base + k] *= inv;
            }
        }
    }
}

// ===========================================================================
// 2. situ_activation_bf16: SiTU gated activation (`silu(gate) * up`) in FP32
// ===========================================================================
//
// Supports:
//   - `p.fused_w13 != 0`: single fused w13 output buffer [M, a_stride] where
//       gate = gate_in[m, 0..N), up = gate_in[m, N..2*N)
//   - `p.fused_w13 == 0`: separate gate_in[M, a_stride] and up_in[M, a_stride]
//
// Here `p.M` is the row count (e.g. tokens * top_k) and `p.N` is `intermediate_size`.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(N, 256), M, 1)
//   threadsPerThreadgroup = (256, 1, 1)
[[kernel]] void situ_activation_bf16(
    device const bfloat* gate_in      [[buffer(0)]],
    device const bfloat* up_in        [[buffer(1)]],
    device bfloat* out                [[buffer(2)]],
    constant GrainSituMoeParams& p    [[buffer(3)]],
    uint2 gid                         [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint m = gid.y;
    if (m >= p.M || i >= p.N) {
        return;
    }

    float g = 0.0f;
    float u = 0.0f;
    if (p.fused_w13 != 0u) {
        const ulong base = grain_offset_2d(m, p.a_stride, 0u);
        g = float(gate_in[base + i]);
        u = float(gate_in[base + p.N + i]);
    } else {
        const ulong off = grain_offset_2d(m, p.a_stride, i);
        g = float(gate_in[off]);
        u = float(up_in[off]);
    }

    // Overflow-safe SiLU: g * sigmoid(g) handles |g| = 1e5 without Inf/NaN.
    const float silu_g = g * grain_situ_sigmoid_f32(g);
    out[grain_offset_2d(m, p.c_stride, i)] = bfloat(silu_g * u);
}

// ===========================================================================
// 3. moe_nvfp4_w4a16_decode_bm1: Grouped Native ModelOpt NVFP4 MoE Decode GEMV
// ===========================================================================
//
// Native ModelOpt NVFP4 format:
//   - Packed FP4 E2M1 weights: [E, N, k_padded / 2] (uint8)
//   - Block-16 FP8 E4M3 scales: [E, N, b_scale_stride] (uint8, b_scale_stride = k_padded / 16)
//   - Per-expert FP32 global scale: `expert_global_scales[E]` (`weight_scale_2`)
//   - Optional BF16 per-expert bias: `W_bias[E, N]` (`p.has_expert_bias != 0`)
//
// Serves BOTH:
//   - Inkling-2-Mini fused [E, 2*I, H] w13_weight (`a_row_map[r] = r / top_k`) and
//     [E, H, I] w2_weight (`a_row_map[r] = r`), AND
//   - Qwen4-35B-A3B-NVFP4 [E, N, K] experts!
//
// Factors the two block-16 E4M3 scales outside each 16-element dot product using
// zero-LUT FP16 bit-identity decode (`grain_fp4_4_scaled_f32` +
// `grain_fp8_e4m3_nonneg_to_float_x16384`), saturating M5 Pro UMA bandwidth (>= 240 GB/s).
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(N, 4), M * top_k, 1)
//   threadsPerThreadgroup = (128, 1, 1)
[[kernel]] void moe_nvfp4_w4a16_decode_bm1(
    device const bfloat* A                   [[buffer(0)]],
    device const uchar* W_packed             [[buffer(1)]],
    device const uchar* W_scales             [[buffer(2)]],
    device const float* expert_global_scales [[buffer(3)]],
    device const bfloat* W_bias              [[buffer(4)]],
    device const int* expert_ids             [[buffer(5)]],
    device const int* a_row_map              [[buffer(6)]],
    device float* C_out                      [[buffer(7)]],
    constant GrainSituMoeParams& p           [[buffer(8)]],
    uint2 tgid                               [[threadgroup_position_in_grid]],
    uint simd_id                             [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 4u + simd_id;
    const uint r = tgid.y;
    const uint total_rows = p.M * p.top_k;
    if (n >= p.N || r >= total_rows) {
        return;
    }

    const int e_i = simd_broadcast_first(expert_ids[r]);
    const int a_row_i = simd_broadcast_first(a_row_map[r]);
    if (e_i < 0 || uint(e_i) >= p.num_experts || a_row_i < 0) {
        if (lane == 0u) {
            C_out[grain_offset_2d(r, p.c_stride, n)] = 0.0f;
        }
        return;
    }

    const uint e = uint(e_i);
    const uint a_row = uint(a_row_i);
    const uint num_blocks32 = p.K >> 5u;
    const uint b_row_bytes = p.k_padded >> 1u;
    const ulong expert_row = ulong(e) * ulong(p.N) + ulong(n);
    const device uchar* W_row = W_packed + expert_row * ulong(b_row_bytes);
    const device uchar* S_row = W_scales + expert_row * ulong(p.b_scale_stride);
    const device bfloat* A_row = A + ulong(a_row) * ulong(p.a_stride);

    float acc = 0.0f;
    for (uint blk = lane; blk < num_blocks32; blk += 32u) {
        const uint4 raw = *reinterpret_cast<device const uint4*>(W_row + ulong(blk) * 16ull);
        const ushort sc01 = *reinterpret_cast<device const ushort*>(S_row + ulong(blk) * 2ull);
        const float s0 = grain_fp8_e4m3_nonneg_to_float_x16384(uchar(sc01 & 0xFFu));
        const float s1 = grain_fp8_e4m3_nonneg_to_float_x16384(uchar(sc01 >> 8u));

        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(A_row + ulong(blk) * 32ull);

        float4 d0 = float4(x4[0]) * grain_fp4_4_scaled_f32(raw.x);
        d0 = fma(float4(x4[1]), grain_fp4_4_scaled_f32(raw.x >> 16u), d0);
        d0 = fma(float4(x4[2]), grain_fp4_4_scaled_f32(raw.y), d0);
        d0 = fma(float4(x4[3]), grain_fp4_4_scaled_f32(raw.y >> 16u), d0);
        const float sum0 = (d0.x + d0.y) + (d0.z + d0.w);

        float4 d1 = float4(x4[4]) * grain_fp4_4_scaled_f32(raw.z);
        d1 = fma(float4(x4[5]), grain_fp4_4_scaled_f32(raw.z >> 16u), d1);
        d1 = fma(float4(x4[6]), grain_fp4_4_scaled_f32(raw.w), d1);
        d1 = fma(float4(x4[7]), grain_fp4_4_scaled_f32(raw.w >> 16u), d1);
        const float sum1 = (d1.x + d1.y) + (d1.z + d1.w);

        acc = fma(sum0, s0, fma(sum1, s1, acc));
    }

    // Optional trailing 16-element NVFP4 block when K % 32 == 16.
    if (((p.K & 16u) != 0u) && lane == 0u) {
        const uint k_tail = num_blocks32 << 5u;
        const uint2 raw = *reinterpret_cast<device const uint2*>(W_row + ulong(k_tail >> 1u));
        const float s0 = grain_fp8_e4m3_nonneg_to_float_x16384(S_row[k_tail >> 4u]);
        const device bfloat4* x4 = reinterpret_cast<device const bfloat4*>(A_row + k_tail);
        float4 d0 = float4(x4[0]) * grain_fp4_4_scaled_f32(raw.x);
        d0 = fma(float4(x4[1]), grain_fp4_4_scaled_f32(raw.x >> 16u), d0);
        d0 = fma(float4(x4[2]), grain_fp4_4_scaled_f32(raw.y), d0);
        d0 = fma(float4(x4[3]), grain_fp4_4_scaled_f32(raw.y >> 16u), d0);
        acc = fma((d0.x + d0.y) + (d0.z + d0.w), s0, acc);
    }

    float total = simd_sum(acc) * expert_global_scales[e];
    if (lane == 0u) {
        if (p.has_expert_bias != 0u) {
            total += float(W_bias[expert_row]);
        }
        C_out[grain_offset_2d(r, p.c_stride, n)] = total;
    }
}

// ===========================================================================
// 4. moe_nvfp4_w4a16_prefill: Grouped NAX-Staged Native ModelOpt NVFP4 MoE Prefill
// ===========================================================================
//
// Each threadgroup owns one (n_tile = 64 cols, expert e) slice, deterministically
// gathers routed token pairs in batches of up to 64 rows, unpacks block-16 NVFP4
// (E2M1 * E4M3) into threadgroup bfloat tiles feeding `bfloat x bfloat -> float` NAX
// `matmul2d`, multiplies by per-expert `expert_global_scales[e]` (+ optional bias),
// and scatters FP32 results to `C_out[r, n]`.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(N, 64), num_experts, 1)
//   threadsPerThreadgroup = (128, 1, 1) (requiredThreadsPerThreadgroup = 128)
[[kernel]] void moe_nvfp4_w4a16_prefill(
    device const bfloat* A                   [[buffer(0)]],
    device const uchar* W_packed             [[buffer(1)]],
    device const uchar* W_scales             [[buffer(2)]],
    device const float* expert_global_scales [[buffer(3)]],
    device const bfloat* W_bias              [[buffer(4)]],
    device const int* expert_ids             [[buffer(5)]],
    device const int* a_row_map              [[buffer(6)]],
    device float* C_out                      [[buffer(7)]],
    constant GrainSituMoeParams& p           [[buffer(8)]],
    uint2 tgid                               [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_index_in_threadgroup]],
    uint simd_id                             [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    const uint n0 = tgid.x * 64u;
    const uint e = tgid.y;
    const uint total_rows = p.M * p.top_k;
    if (n0 >= p.N || e >= p.num_experts) {
        return;
    }

    // Expert 0 cleanly zeroes skipped/invalid rows so poisoned buffers stay NaN-free.
    if (e == 0u) {
        for (uint r = 0u; r < total_rows; ++r) {
            const int eid = expert_ids[r];
            const int ar = a_row_map[r];
            if (eid < 0 || uint(eid) >= p.num_experts || ar < 0) {
                if (tid < 64u && (n0 + tid) < p.N) {
                    C_out[grain_offset_2d(r, p.c_stride, n0 + tid)] = 0.0f;
                }
            }
        }
    }

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat tg_A[64 * 64];
    threadgroup bfloat tg_B[64 * 64];
    threadgroup uint   tg_rows[64];
    threadgroup uint   tg_arows[64];
    threadgroup uint   tg_sg_tot[2];

    auto tgA_tensor = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_A, dextents<int32_t, 2>(64, 64));
    auto tgB_tensor = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_B, dextents<int32_t, 2>(64, 64));

    const uint b_row_bytes = p.k_padded >> 1u;
    const ulong expert_base_row = ulong(e) * ulong(p.N);
    const float global_scale = expert_global_scales[e];
    const uint num_k_steps = grain_div_ceil_u32(p.K, 64u);

    uint scan_pos = 0u;
    while (scan_pos < total_rows) {
        uint batch_m = 0u;
        while (scan_pos < total_rows && batch_m < 64u) {
            const uint step_len = min(64u - batch_m, total_rows - scan_pos);
            bool match = false;
            int ar = -1;
            if (tid < step_len) {
                const uint r = scan_pos + tid;
                const int eid = expert_ids[r];
                ar = a_row_map[r];
                match = (eid == int(e)) && (ar >= 0);
            }
            const uint flag = match ? 1u : 0u;
            const uint sg_off = simd_prefix_exclusive_sum(flag);
            const uint sg_tot = simd_sum(flag);
            if (lane == 0u && simd_id < 2u) {
                tg_sg_tot[simd_id] = sg_tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint tot0 = tg_sg_tot[0];
            const uint tot1 = tg_sg_tot[1];
            if (flag != 0u) {
                const uint dst = batch_m + ((simd_id == 0u) ? 0u : tot0) + sg_off;
                tg_rows[dst] = scan_pos + tid;
                tg_arows[dst] = uint(ar);
            }
            batch_m += tot0 + tot1;
            scan_pos += step_len;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (batch_m == 0u) {
            break;
        }

        auto cAcc = op.template get_destination_cooperative_tensor<decltype(tgA_tensor), decltype(tgB_tensor), float>();
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                cAcc[i] = 0.0f;
            }
        }

        const uint ln = tid >> 1u;      // 0..63
        const uint half_row = tid & 1u; // 0..1 (32 contiguous K elems per thread)
        const uint gn = n0 + ln;
        const ulong expert_row = expert_base_row + ulong(gn);
        const ulong b_row_base = expert_row * ulong(b_row_bytes);
        const ulong s_row_base = expert_row * ulong(p.b_scale_stride);

        for (uint step = 0u; step < num_k_steps; ++step) {
            const uint k_chunk = step * 64u + half_row * 32u;

            // Stage tg_A[ln, half_row*32 .. +32)
            threadgroup bfloat4* dstA4 = reinterpret_cast<threadgroup bfloat4*>(
                tg_A + ln * 64u + half_row * 32u);
            if (ln < batch_m && k_chunk < p.K) {
                const uint ar = tg_arows[ln];
                const uint avail = min(32u, p.K - k_chunk);
                if (avail == 32u) {
                    const device bfloat4* srcA4 = reinterpret_cast<device const bfloat4*>(
                        A + grain_offset_2d(ar, p.a_stride, k_chunk));
                    GRAIN_UNROLL_FULL
                    for (uint j = 0u; j < 8u; ++j) {
                        dstA4[j] = srcA4[j];
                    }
                } else {
                    const ulong a_base = grain_offset_2d(ar, p.a_stride, k_chunk);
                    threadgroup bfloat* dstA1 = tg_A + ln * 64u + half_row * 32u;
                    for (uint j = 0u; j < 32u; ++j) {
                        dstA1[j] = (j < avail) ? A[a_base + j] : bfloat(0.0f);
                    }
                }
            } else {
                GRAIN_UNROLL_FULL
                for (uint j = 0u; j < 8u; ++j) {
                    dstA4[j] = bfloat4(bfloat(0.0f));
                }
            }

            // Stage tg_B[ln, half_row*32 .. +32) unpacked from block-16 NVFP4
            threadgroup bfloat4* dstB4 = reinterpret_cast<threadgroup bfloat4*>(
                tg_B + ln * 64u + half_row * 32u);
            if (gn < p.N && k_chunk < p.K) {
                const uint avail = min(32u, p.K - k_chunk);
                const ulong b_off = b_row_base + ulong(k_chunk >> 1u);
                const ulong s_off = s_row_base + ulong(k_chunk >> 4u);
                if (avail == 32u) {
                    const uint4 raw = *reinterpret_cast<device const uint4*>(W_packed + b_off);
                    const uchar sc0 = W_scales[s_off];
                    const uchar sc1 = W_scales[s_off + 1ull];
                    dstB4[0] = bfloat4(grain_unpack_4o6_4(ushort(raw.x), sc0));
                    dstB4[1] = bfloat4(grain_unpack_4o6_4(ushort(raw.x >> 16u), sc0));
                    dstB4[2] = bfloat4(grain_unpack_4o6_4(ushort(raw.y), sc0));
                    dstB4[3] = bfloat4(grain_unpack_4o6_4(ushort(raw.y >> 16u), sc0));
                    dstB4[4] = bfloat4(grain_unpack_4o6_4(ushort(raw.z), sc1));
                    dstB4[5] = bfloat4(grain_unpack_4o6_4(ushort(raw.z >> 16u), sc1));
                    dstB4[6] = bfloat4(grain_unpack_4o6_4(ushort(raw.w), sc1));
                    dstB4[7] = bfloat4(grain_unpack_4o6_4(ushort(raw.w >> 16u), sc1));
                } else {
                    // 16-element tail block (K % 32 == 16)
                    const uint2 raw = *reinterpret_cast<device const uint2*>(W_packed + b_off);
                    const uchar sc0 = W_scales[s_off];
                    dstB4[0] = bfloat4(grain_unpack_4o6_4(ushort(raw.x), sc0));
                    dstB4[1] = bfloat4(grain_unpack_4o6_4(ushort(raw.x >> 16u), sc0));
                    dstB4[2] = bfloat4(grain_unpack_4o6_4(ushort(raw.y), sc0));
                    dstB4[3] = bfloat4(grain_unpack_4o6_4(ushort(raw.y >> 16u), sc0));
                    dstB4[4] = bfloat4(bfloat(0.0f));
                    dstB4[5] = bfloat4(bfloat(0.0f));
                    dstB4[6] = bfloat4(bfloat(0.0f));
                    dstB4[7] = bfloat4(bfloat(0.0f));
                }
            } else {
                GRAIN_UNROLL_FULL
                for (uint j = 0u; j < 8u; ++j) {
                    dstB4[j] = bfloat4(bfloat(0.0f));
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tgA_tensor, tgB_tensor, cAcc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Epilogue: multiply by per-expert global_scale + optional BF16 bias and scatter.
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (grain_ct_valid(cAcc, i)) {
                auto idx = cAcc.get_multidimensional_index(i);
                const uint col = uint(idx[0]);
                const uint row_l = uint(idx[1]);
                const uint out_n = n0 + col;
                if (row_l < batch_m && out_n < p.N) {
                    float val = cAcc[i] * global_scale;
                    if (p.has_expert_bias != 0u) {
                        val += float(W_bias[expert_base_row + ulong(out_n)]);
                    }
                    C_out[grain_offset_2d(tg_rows[row_l], p.c_stride, out_n)] = val;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
