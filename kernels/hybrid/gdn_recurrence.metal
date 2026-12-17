#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "grain/common.h"
#include "grain/packed_numeric.h"
#include "grain/abi/hybrid_sidecar.h"

using namespace metal;
using namespace mpp::tensor_ops;

// Canonical FP32 Gated DeltaNet (GDN) Recurrence Kernels (report.md §1.2 / S35):
//
//   v_pred = S_{t-1} @ k_t
//   delta  = beta_t * (v_t - v_pred)
//   S_t    = alpha_t * S_{t-1} + outer(delta, k_t)
//   y_t    = S_t @ q_t
//
// CRITICAL GDN STATE PRECISION & NULL-ROW IMMUTABILITY LAWS:
// 1. Recurrent state S_t [H_gdn, d_v, d_k] MUST remain strictly FP32 in ContinuationPool
//    (never 4-bit or uncompensated 8-bit).
// 2. ContinuationPool row 0 is the immutable zeroed null row: whenever
//    `slot <= 0 || uint(slot) >= p.num_state_rows`, kernels NEVER read or write `state_pool`
//    and cleanly write `bfloat(0.0f)` to `Y_out` (overwriting poisoned outputs).
// 3. All state indexing uses 64-bit `ulong` stride arithmetic (`grain_offset_2d`).
//
// Both `gdn_decode_step_fp32` and `gdn_prefill_chunk_fp32` parallelize cleanly across
// independent `v` rows (1 simdgroup = 32 lanes per `v` row, 4 simdgroups / TG):
//   - `gdn_decode_step_fp32`   grid = (div_ceil(head_v_dim, 4), num_heads, B), TG = (128, 1, 1)
//   - `gdn_prefill_chunk_fp32` grid = (div_ceil(head_v_dim, 4), num_heads, 1), TG = (128, 1, 1)
//     (holds S[h, v, 0..d_k) in registers across the entire sequential chunk M = p.B,
//      reading S once before t=0 and writing S once after t=M-1!)

GRAIN_INLINE ulong gdn_head_state_base(uint slot,
                                       uint h,
                                       constant GrainGdnStepParams& p) {
    const ulong packed_stride = ulong(p.num_heads) * ulong(p.head_v_dim) * ulong(p.head_k_dim);
    const ulong row_stride = (p.state_row_stride > 0u) ? ulong(p.state_row_stride) : packed_stride;
    const ulong head_elems = ulong(p.head_v_dim) * ulong(p.head_k_dim);
    return grain_offset_2d_u64(ulong(slot), row_stride, ulong(p.state_offset_f32))
         + ulong(h) * head_elems;
}

// Batched single-token decode step (B slots, 1 token per slot).
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(head_v_dim, 4), num_heads, B)
//   threadsPerThreadgroup = (128, 1, 1)
[[kernel]] void gdn_decode_step_fp32(
    device const bfloat* Q                [[buffer(0)]],
    device const bfloat* K                [[buffer(1)]],
    device const bfloat* V                [[buffer(2)]],
    device const float* alpha             [[buffer(3)]],
    device const float* beta              [[buffer(4)]],
    device const int* slot_ids            [[buffer(5)]],
    device float* state_pool              [[buffer(6)]],
    device bfloat* Y_out                  [[buffer(7)]],
    constant GrainGdnStepParams& p        [[buffer(8)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint simd_id                          [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]])
{
    const uint v = tgid.x * 4u + simd_id;
    const uint h = tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || h >= p.num_heads || v >= p.head_v_dim) {
        return;
    }

    const uint d_k = p.head_k_dim;
    const uint d_v = p.head_v_dim;
    const ulong y_off = grain_offset_2d(b, p.out_stride, h * d_v + v);

    const int slot = slot_ids[b];
    if (slot <= 0 || uint(slot) >= p.num_state_rows || d_k == 0u) {
        if (lane == 0u) {
            Y_out[y_off] = bfloat(0.0f);
        }
        return;
    }

    const ulong s_row_base = gdn_head_state_base(uint(slot), h, p) + ulong(v) * ulong(d_k);
    const ulong qk_base = grain_offset_2d(b, p.qkv_stride, h * d_k);
    const float v_val = float(V[grain_offset_2d(b, p.qkv_stride, h * d_v + v)]);
    const float a_val = alpha[grain_offset_2d(b, p.num_heads, h)];
    const float b_val = beta[grain_offset_2d(b, p.num_heads, h)];

    if (d_k <= 128u) {
        const uint k0 = lane * 4u;
        float4 s_reg = float4(0.0f);
        float4 k_reg = float4(0.0f);
        float4 q_reg = float4(0.0f);

        if (k0 + 3u < d_k && ((s_row_base & 3ull) == 0ull) && ((qk_base & 3ull) == 0ull)) {
            s_reg = *reinterpret_cast<device const float4*>(state_pool + s_row_base + k0);
            k_reg = float4(*reinterpret_cast<device const bfloat4*>(K + qk_base + k0));
            q_reg = float4(*reinterpret_cast<device const bfloat4*>(Q + qk_base + k0));
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < d_k) {
                    s_reg[j] = state_pool[s_row_base + k0 + j];
                    k_reg[j] = float(K[qk_base + k0 + j]);
                    q_reg[j] = float(Q[qk_base + k0 + j]);
                }
            }
        }

        const float v_pred = simd_sum(dot(s_reg, k_reg));
        const float delta = b_val * (v_val - v_pred);
        const float4 s_new = fma(float4(a_val), s_reg, float4(delta) * k_reg);

        if (k0 + 3u < d_k && ((s_row_base & 3ull) == 0ull)) {
            *reinterpret_cast<device float4*>(state_pool + s_row_base + k0) = s_new;
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < d_k) {
                    state_pool[s_row_base + k0 + j] = s_new[j];
                }
            }
        }

        const float y_val = simd_sum(dot(s_new, q_reg));
        if (lane == 0u) {
            Y_out[y_off] = bfloat(y_val);
        }
    } else if (d_k <= 256u) {
        const uint k0 = lane * 8u;
        const uint k1 = k0 + 4u;
        float4 s0 = float4(0.0f), s1 = float4(0.0f);
        float4 k0_reg = float4(0.0f), k1_reg = float4(0.0f);
        float4 q0_reg = float4(0.0f), q1_reg = float4(0.0f);

        if (k1 + 3u < d_k && ((s_row_base & 3ull) == 0ull) && ((qk_base & 3ull) == 0ull)) {
            s0 = *reinterpret_cast<device const float4*>(state_pool + s_row_base + k0);
            s1 = *reinterpret_cast<device const float4*>(state_pool + s_row_base + k1);
            k0_reg = float4(*reinterpret_cast<device const bfloat4*>(K + qk_base + k0));
            k1_reg = float4(*reinterpret_cast<device const bfloat4*>(K + qk_base + k1));
            q0_reg = float4(*reinterpret_cast<device const bfloat4*>(Q + qk_base + k0));
            q1_reg = float4(*reinterpret_cast<device const bfloat4*>(Q + qk_base + k1));
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < d_k) {
                    s0[j] = state_pool[s_row_base + k0 + j];
                    k0_reg[j] = float(K[qk_base + k0 + j]);
                    q0_reg[j] = float(Q[qk_base + k0 + j]);
                }
                if (k1 + j < d_k) {
                    s1[j] = state_pool[s_row_base + k1 + j];
                    k1_reg[j] = float(K[qk_base + k1 + j]);
                    q1_reg[j] = float(Q[qk_base + k1 + j]);
                }
            }
        }

        const float v_pred = simd_sum(dot(s0, k0_reg) + dot(s1, k1_reg));
        const float delta = b_val * (v_val - v_pred);
        const float4 s0_new = fma(float4(a_val), s0, float4(delta) * k0_reg);
        const float4 s1_new = fma(float4(a_val), s1, float4(delta) * k1_reg);

        if (k1 + 3u < d_k && ((s_row_base & 3ull) == 0ull)) {
            *reinterpret_cast<device float4*>(state_pool + s_row_base + k0) = s0_new;
            *reinterpret_cast<device float4*>(state_pool + s_row_base + k1) = s1_new;
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < d_k) state_pool[s_row_base + k0 + j] = s0_new[j];
                if (k1 + j < d_k) state_pool[s_row_base + k1 + j] = s1_new[j];
            }
        }

        const float y_val = simd_sum(dot(s0_new, q0_reg) + dot(s1_new, q1_reg));
        if (lane == 0u) {
            Y_out[y_off] = bfloat(y_val);
        }
    } else {
        // General streaming fallback for d_k > 256
        float vp_part = 0.0f;
        for (uint k = lane; k < d_k; k += 32u) {
            vp_part = fma(state_pool[s_row_base + k], float(K[qk_base + k]), vp_part);
        }
        const float v_pred = simd_sum(vp_part);
        const float delta = b_val * (v_val - v_pred);

        float y_part = 0.0f;
        for (uint k = lane; k < d_k; k += 32u) {
            const float s_old = state_pool[s_row_base + k];
            const float kv = float(K[qk_base + k]);
            const float s_new = fma(a_val, s_old, delta * kv);
            state_pool[s_row_base + k] = s_new;
            y_part = fma(s_new, float(Q[qk_base + k]), y_part);
        }
        const float y_val = simd_sum(y_part);
        if (lane == 0u) {
            Y_out[y_off] = bfloat(y_val);
        }
    }
}

// Sequential chunk prefill step (M = p.B tokens on ContinuationPool slot = slot_ids[0]).
// Keeps FP32 recurrent state row S[h, v, 0..d_k) resident in registers for the entire chunk!
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(head_v_dim, 4), num_heads, 1)
//   threadsPerThreadgroup = (128, 1, 1)
[[kernel]] void gdn_prefill_chunk_fp32(
    device const bfloat* Q                [[buffer(0)]],
    device const bfloat* K                [[buffer(1)]],
    device const bfloat* V                [[buffer(2)]],
    device const float* alpha             [[buffer(3)]],
    device const float* beta              [[buffer(4)]],
    device const int* slot_ids            [[buffer(5)]],
    device float* state_pool              [[buffer(6)]],
    device bfloat* Y_out                  [[buffer(7)]],
    constant GrainGdnStepParams& p        [[buffer(8)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint simd_id                          [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]])
{
    const uint v = tgid.x * 4u + simd_id;
    const uint h = tgid.y;
    const uint M = p.B;
    if (h >= p.num_heads || v >= p.head_v_dim || M == 0u) {
        return;
    }

    const uint d_k = p.head_k_dim;
    const uint d_v = p.head_v_dim;
    const int slot = slot_ids[0];
    if (slot <= 0 || uint(slot) >= p.num_state_rows || d_k == 0u) {
        if (lane == 0u) {
            for (uint t = 0u; t < M; ++t) {
                Y_out[grain_offset_2d(t, p.out_stride, h * d_v + v)] = bfloat(0.0f);
            }
        }
        return;
    }

    const ulong s_row_base = gdn_head_state_base(uint(slot), h, p) + ulong(v) * ulong(d_k);

    if (d_k <= 128u) {
        const uint k0 = lane * 4u;
        const bool s_vec = (k0 + 3u < d_k) && ((s_row_base & 3ull) == 0ull);
        float4 s_reg = float4(0.0f);
        if (s_vec) {
            s_reg = *reinterpret_cast<device const float4*>(state_pool + s_row_base + k0);
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < d_k) {
                    s_reg[j] = state_pool[s_row_base + k0 + j];
                }
            }
        }

        for (uint t = 0u; t < M; ++t) {
            const ulong qk_base = grain_offset_2d(t, p.qkv_stride, h * d_k);
            float4 k_reg = float4(0.0f);
            float4 q_reg = float4(0.0f);
            if (k0 + 3u < d_k && ((qk_base & 3ull) == 0ull)) {
                k_reg = float4(*reinterpret_cast<device const bfloat4*>(K + qk_base + k0));
                q_reg = float4(*reinterpret_cast<device const bfloat4*>(Q + qk_base + k0));
            } else {
                GRAIN_UNROLL_FULL
                for (uint j = 0u; j < 4u; ++j) {
                    if (k0 + j < d_k) {
                        k_reg[j] = float(K[qk_base + k0 + j]);
                        q_reg[j] = float(Q[qk_base + k0 + j]);
                    }
                }
            }

            const float v_val = float(V[grain_offset_2d(t, p.qkv_stride, h * d_v + v)]);
            const float a_val = alpha[grain_offset_2d(t, p.num_heads, h)];
            const float b_val = beta[grain_offset_2d(t, p.num_heads, h)];

            const float v_pred = simd_sum(dot(s_reg, k_reg));
            const float delta = b_val * (v_val - v_pred);
            s_reg = fma(float4(a_val), s_reg, float4(delta) * k_reg);

            const float y_val = simd_sum(dot(s_reg, q_reg));
            if (lane == 0u) {
                Y_out[grain_offset_2d(t, p.out_stride, h * d_v + v)] = bfloat(y_val);
            }
        }

        if (s_vec) {
            *reinterpret_cast<device float4*>(state_pool + s_row_base + k0) = s_reg;
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < d_k) {
                    state_pool[s_row_base + k0 + j] = s_reg[j];
                }
            }
        }
    } else if (d_k <= 256u) {
        const uint k0 = lane * 8u;
        const uint k1 = k0 + 4u;
        const bool s_vec = (k1 + 3u < d_k) && ((s_row_base & 3ull) == 0ull);
        float4 s0 = float4(0.0f), s1 = float4(0.0f);
        if (s_vec) {
            s0 = *reinterpret_cast<device const float4*>(state_pool + s_row_base + k0);
            s1 = *reinterpret_cast<device const float4*>(state_pool + s_row_base + k1);
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < d_k) s0[j] = state_pool[s_row_base + k0 + j];
                if (k1 + j < d_k) s1[j] = state_pool[s_row_base + k1 + j];
            }
        }

        for (uint t = 0u; t < M; ++t) {
            const ulong qk_base = grain_offset_2d(t, p.qkv_stride, h * d_k);
            float4 k0_reg = float4(0.0f), k1_reg = float4(0.0f);
            float4 q0_reg = float4(0.0f), q1_reg = float4(0.0f);
            if (k1 + 3u < d_k && ((qk_base & 3ull) == 0ull)) {
                k0_reg = float4(*reinterpret_cast<device const bfloat4*>(K + qk_base + k0));
                k1_reg = float4(*reinterpret_cast<device const bfloat4*>(K + qk_base + k1));
                q0_reg = float4(*reinterpret_cast<device const bfloat4*>(Q + qk_base + k0));
                q1_reg = float4(*reinterpret_cast<device const bfloat4*>(Q + qk_base + k1));
            } else {
                GRAIN_UNROLL_FULL
                for (uint j = 0u; j < 4u; ++j) {
                    if (k0 + j < d_k) {
                        k0_reg[j] = float(K[qk_base + k0 + j]);
                        q0_reg[j] = float(Q[qk_base + k0 + j]);
                    }
                    if (k1 + j < d_k) {
                        k1_reg[j] = float(K[qk_base + k1 + j]);
                        q1_reg[j] = float(Q[qk_base + k1 + j]);
                    }
                }
            }

            const float v_val = float(V[grain_offset_2d(t, p.qkv_stride, h * d_v + v)]);
            const float a_val = alpha[grain_offset_2d(t, p.num_heads, h)];
            const float b_val = beta[grain_offset_2d(t, p.num_heads, h)];

            const float v_pred = simd_sum(dot(s0, k0_reg) + dot(s1, k1_reg));
            const float delta = b_val * (v_val - v_pred);
            s0 = fma(float4(a_val), s0, float4(delta) * k0_reg);
            s1 = fma(float4(a_val), s1, float4(delta) * k1_reg);

            const float y_val = simd_sum(dot(s0, q0_reg) + dot(s1, q1_reg));
            if (lane == 0u) {
                Y_out[grain_offset_2d(t, p.out_stride, h * d_v + v)] = bfloat(y_val);
            }
        }

        if (s_vec) {
            *reinterpret_cast<device float4*>(state_pool + s_row_base + k0) = s0;
            *reinterpret_cast<device float4*>(state_pool + s_row_base + k1) = s1;
        } else {
            GRAIN_UNROLL_FULL
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < d_k) state_pool[s_row_base + k0 + j] = s0[j];
                if (k1 + j < d_k) state_pool[s_row_base + k1 + j] = s1[j];
            }
        }
    } else {
        for (uint t = 0u; t < M; ++t) {
            const ulong qk_base = grain_offset_2d(t, p.qkv_stride, h * d_k);
            const float v_val = float(V[grain_offset_2d(t, p.qkv_stride, h * d_v + v)]);
            const float a_val = alpha[grain_offset_2d(t, p.num_heads, h)];
            const float b_val = beta[grain_offset_2d(t, p.num_heads, h)];

            float vp_part = 0.0f;
            for (uint k = lane; k < d_k; k += 32u) {
                vp_part = fma(state_pool[s_row_base + k], float(K[qk_base + k]), vp_part);
            }
            const float v_pred = simd_sum(vp_part);
            const float delta = b_val * (v_val - v_pred);

            float y_part = 0.0f;
            for (uint k = lane; k < d_k; k += 32u) {
                const float s_old = state_pool[s_row_base + k];
                const float kv = float(K[qk_base + k]);
                const float s_new = fma(a_val, s_old, delta * kv);
                state_pool[s_row_base + k] = s_new;
                y_part = fma(s_new, float(Q[qk_base + k]), y_part);
            }
            const float y_val = simd_sum(y_part);
            if (lane == 0u) {
                Y_out[grain_offset_2d(t, p.out_stride, h * d_v + v)] = bfloat(y_val);
            }
        }
    }
}

// ===========================================================================
// Wave 2A: Parallel Time-Tiled GDN Conv1d Prefill + Chunked WY NAX GDN Prefill
// ===========================================================================

GRAIN_INLINE float gdn_prefill_sigmoid_f32(float z) {
    if (z >= 0.0f) {
        const float e = exp(-z);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(z);
    return e / (1.0f + e);
}

// Parallel time-tiled causal depthwise conv1d (kernel_size = 4) for GDN prefill.
// Race-free in-place ContinuationPool conv tail update:
//   - tgid.y == 0 reads initial conv tail [s0, s1, s2] from state_pool, computes t in [0..16),
//     and then writes final conv tail after all valid tokens [0..valid_M) back to state_pool.
//   - tgid.y >= 1 (t_start >= 16) reads strictly from qkv_in (zero state_pool access -> zero RAW race!).
// Skips padded rows (positions[t] < 0 -> writes bfloat(0.0f), no state mutation) and
// enforces strict null-row-0 immutability.
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(conv_channels, 128), div_ceil(M, 16), 1)
//   threadsPerThreadgroup = (128, 1, 1)
[[kernel]] void gdn_conv1d_prefill_bf16(
    device const bfloat* qkv_in      [[buffer(0)]], // [M, conv_channels]
    device const bfloat* conv_w      [[buffer(1)]], // [conv_channels, 4] (oldest..current)
    device const int* positions      [[buffer(2)]], // [M] (< 0 => padded)
    device const int* slot_ids       [[buffer(3)]], // [1]
    device bfloat* state_pool_bf16   [[buffer(4)]], // [num_state_rows, state_row_stride_f32 * 2]
    device bfloat* qkv_out           [[buffer(5)]], // [M, conv_channels]
    constant GrainGdnPrefillParams& p[[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    const uint C = p.conv_channels;
    const uint c = tgid.x * 128u + tid;
    const uint t_start = tgid.y * 16u;
    if (c >= C || t_start >= p.M || p.M == 0u) {
        return;
    }

    const uint t_end = min(t_start + 16u, p.M);

    // Find valid prefix length valid_M where positions[0..valid_M) >= 0 (binary search, O(log M))
    uint lo = 0u;
    uint hi = p.M;
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1u;
        if (positions[mid] >= 0) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    const uint valid_M = lo;

    const ulong w_base = ulong(c) * 4ull;
    const float w0 = float(conv_w[w_base + 0ull]);
    const float w1 = float(conv_w[w_base + 1ull]);
    const float w2 = float(conv_w[w_base + 2ull]);
    const float w3 = float(conv_w[w_base + 3ull]);

    const int slot = slot_ids[0];
    const bool valid_slot = (slot > 0) && (uint(slot) < p.num_state_rows);
    const ulong row_stride_bf16 = ulong(p.state_row_stride_f32) * 2ull;
    const ulong s_base = valid_slot
        ? (ulong(uint(slot)) * row_stride_bf16 + ulong(p.conv_offset_bf16) + ulong(c) * 3ull)
        : 0ull;

    if (tgid.y == 0u) {
        const float init_s0 = valid_slot ? float(state_pool_bf16[s_base + 0ull]) : 0.0f;
        const float init_s1 = valid_slot ? float(state_pool_bf16[s_base + 1ull]) : 0.0f;
        const float init_s2 = valid_slot ? float(state_pool_bf16[s_base + 2ull]) : 0.0f;

        float s0 = init_s0;
        float s1 = init_s1;
        float s2 = init_s2;

        for (uint t = 0u; t < t_end; ++t) {
            const ulong io_off = ulong(t) * ulong(C) + ulong(c);
            if (t >= valid_M || positions[t] < 0) {
                qkv_out[io_off] = bfloat(0.0f);
            } else {
                const float x_cur = float(qkv_in[io_off]);
                const float conv_val = fma(x_cur, w3, fma(s2, w2, fma(s1, w1, s0 * w0)));
                if (p.gate_mode != 0u) {
                    const float rounded = float(bfloat(conv_val));
                    qkv_out[io_off] = bfloat(rounded * gdn_prefill_sigmoid_f32(rounded));
                } else {
                    qkv_out[io_off] = bfloat(conv_val);
                }
                s0 = s1;
                s1 = s2;
                s2 = x_cur;
            }
        }

        // Write final tail state after all valid_M tokens (strictly null-row-0 immutable)
        if (valid_slot && valid_M > 0u) {
            const float end_s2 = float(qkv_in[ulong(valid_M - 1u) * ulong(C) + ulong(c)]);
            const float end_s1 = (valid_M >= 2u)
                ? float(qkv_in[ulong(valid_M - 2u) * ulong(C) + ulong(c)])
                : init_s2;
            const float end_s0 = (valid_M >= 3u)
                ? float(qkv_in[ulong(valid_M - 3u) * ulong(C) + ulong(c)])
                : ((valid_M == 2u) ? init_s2 : init_s1);
            state_pool_bf16[s_base + 0ull] = bfloat(end_s0);
            state_pool_bf16[s_base + 1ull] = bfloat(end_s1);
            state_pool_bf16[s_base + 2ull] = bfloat(end_s2);
        }
    } else {
        if (t_start >= valid_M) {
            for (uint t = t_start; t < t_end; ++t) {
                qkv_out[ulong(t) * ulong(C) + ulong(c)] = bfloat(0.0f);
            }
            return;
        }
        float s0 = float(qkv_in[ulong(t_start - 3u) * ulong(C) + ulong(c)]);
        float s1 = float(qkv_in[ulong(t_start - 2u) * ulong(C) + ulong(c)]);
        float s2 = float(qkv_in[ulong(t_start - 1u) * ulong(C) + ulong(c)]);

        for (uint t = t_start; t < t_end; ++t) {
            const ulong io_off = ulong(t) * ulong(C) + ulong(c);
            if (t >= valid_M || positions[t] < 0) {
                qkv_out[io_off] = bfloat(0.0f);
            } else {
                const float x_cur = float(qkv_in[io_off]);
                const float conv_val = fma(x_cur, w3, fma(s2, w2, fma(s1, w1, s0 * w0)));
                if (p.gate_mode != 0u) {
                    const float rounded = float(bfloat(conv_val));
                    qkv_out[io_off] = bfloat(rounded * gdn_prefill_sigmoid_f32(rounded));
                } else {
                    qkv_out[io_off] = bfloat(conv_val);
                }
                s0 = s1;
                s1 = s2;
                s2 = x_cur;
            }
        }
    }
}

// Threadgroup union for Stage 1 Chunked WY NAX GDN intra-chunk solve (25 KiB total).
// Stride = 68 bfloats (136 B = 128 B + 8 B) eliminates 32-way TG bank conflicts on transposes!
constant constexpr uint kGdnTgBStride = 68u;

union GdnWyScratch {
    struct {
        bfloat B0[64 * kGdnTgBStride]; // 8.5 KiB
        bfloat B1[64 * kGdnTgBStride]; // 8.5 KiB
    } b;
    float F[64 * 64];                  // 16 KiB (exact FP32 triangular solve)
};

// Workspace byte offsets within each GRAIN_GDN_WY_CHUNK_BYTES (73792 B) per-(chunk, v_head) slab:
//   [0..16384)     bfloat W[64, 128]
//   [16384..32768) bfloat U0[64, 128]
//   [32768..40960) bfloat M_causal[64, 64]
//   [40960..57344) bfloat QG[64, 128]
//   [57344..73728) bfloat KT[128, 64]
//   [73728..73792) float  meta[16] (meta[0] = decay_end = exp(G_end))
constant constexpr ulong kGdnWsOffW    = 0ull;
constant constexpr ulong kGdnWsOffU0   = 16384ull;
constant constexpr ulong kGdnWsOffM    = 32768ull;
constant constexpr ulong kGdnWsOffQG   = 40960ull;
constant constexpr ulong kGdnWsOffKT   = 57344ull;
constant constexpr ulong kGdnWsOffMeta = 73728ull;

// Exact FP32 in-place 64x64 unit lower-triangular inversion T = (I + L)^{-1} in u01.F[64*64].
// 4x16 block-recursive algorithm: 5 threadgroup barriers total (vs 63!), using the strictly
// upper-triangular half of u01.F as temporary FP32 scratch (re-zeroed before returning).
GRAIN_INLINE void gdn_invert_unit_lower_64x64(threadgroup float* F,
                                              uint tid,
                                              uint simd_id,
                                              uint lane)
{
    // Step A: Invert four independent 16x16 diagonal blocks in parallel (1 simdgroup/block, 0 TG barriers!)
    {
        const uint base = simd_id * 16u;
        for (uint i = 1u; i < 16u; ++i) {
            const float l_ij = (lane < i) ? F[(base + i) * 64u + (base + lane)] : 0.0f;
            float acc = l_ij;
            for (uint k = 1u; k < i; ++k) {
                const float l_ik = simd_shuffle(l_ij, k);
                if (lane < k) {
                    acc = fma(l_ik, F[(base + k) * 64u + (base + lane)], acc);
                }
            }
            if (lane < i) {
                F[(base + i) * 64u + (base + lane)] = -acc;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step B: Merge 16x16 -> 32x32 for blocks (16..31, 0..15) and (48..63, 32..47) in parallel
    // 64 threads per block (256 elems / 64 = 4 elems/thread), scratch in upper-right (col_off+r, row_off+c).
    {
        const uint blk = tid >> 6u;       // 0 or 1
        const uint ltid = tid & 63u;      // 0..63
        const uint col_off = blk * 32u;
        const uint row_off = col_off + 16u;

        // B1: Tmp = L_10 * T_00
        for (uint idx = ltid; idx < 256u; idx += 64u) {
            const uint r = idx >> 4u;
            const uint c = idx & 15u;
            float sum = F[(row_off + r) * 64u + (col_off + c)]; // k == c (T_00[c,c] == 1)
            for (uint k = c + 1u; k < 16u; ++k) {
                sum = fma(F[(row_off + r) * 64u + (col_off + k)],
                          F[(col_off + k) * 64u + (col_off + c)],
                          sum);
            }
            F[(col_off + r) * 64u + (row_off + c)] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // B2: T_10 = -T_11 * Tmp, and re-zero scratch
        for (uint idx = ltid; idx < 256u; idx += 64u) {
            const uint r = idx >> 4u;
            const uint c = idx & 15u;
            float sum = F[(col_off + r) * 64u + (row_off + c)]; // k == r (T_11[r,r] == 1)
            for (uint k = 0u; k < r; ++k) {
                sum = fma(F[(row_off + r) * 64u + (row_off + k)],
                          F[(col_off + k) * 64u + (row_off + c)],
                          sum);
            }
            F[(row_off + r) * 64u + (col_off + c)] = -sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = ltid; idx < 256u; idx += 64u) {
            const uint r = idx >> 4u;
            const uint c = idx & 15u;
            F[(col_off + r) * 64u + (row_off + c)] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step C: Merge 32x32 -> 64x64 for bottom-left 32x32 block (32..63, 0..31)
    // 128 threads -> 8 elems/thread, scratch in upper-right 32x32 block (0..31, 32..63).
    {
        // C1: Tmp = L_10 * T_00
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5u;
            const uint c = idx & 31u;
            float sum = F[(32u + r) * 64u + c]; // k == c
            for (uint k = c + 1u; k < 32u; ++k) {
                sum = fma(F[(32u + r) * 64u + k], F[k * 64u + c], sum);
            }
            F[r * 64u + (32u + c)] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // C2: T_10 = -T_11 * Tmp
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5u;
            const uint c = idx & 31u;
            float sum = F[r * 64u + (32u + c)]; // k == r
            for (uint k = 0u; k < r; ++k) {
                sum = fma(F[(32u + r) * 64u + (32u + k)], F[k * 64u + (32u + c)], sum);
            }
            F[(32u + r) * 64u + c] = -sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5u;
            const uint c = idx & 31u;
            F[r * 64u + (32u + c)] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ===========================================================================
// Stage 1: gdn_wy_intra_chunk_fp32 — Parallel Across (num_chunks, Hv) with
//          Bank-Conflict-Free Stride-68 TG + float4/bfloat4 + Hardware MPP Store
// ===========================================================================
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(M, 64), num_v_heads, 1)
//   threadsPerThreadgroup = (128, 1, 1) (requiredThreadsPerThreadgroup = 128)
[[kernel]] void gdn_wy_intra_chunk_fp32(
    device const float* Q_f32        [[buffer(0)]], // [M, qk_stride] (Hk * dk)
    device const float* K_f32        [[buffer(1)]], // [M, qk_stride] (Hk * dk)
    device const bfloat* V_bf16      [[buffer(2)]], // [M, v_stride]  (Hv * dv)
    device const float* decay_f32    [[buffer(3)]], // [M, Hv]
    device const float* beta_f32     [[buffer(4)]], // [M, Hv]
    device const int* positions      [[buffer(5)]], // [M] (< 0 => padded identity)
    device uchar* wy_ws              [[buffer(6)]], // [num_chunks * Hv * GRAIN_GDN_WY_CHUNK_BYTES]
    constant GrainGdnPrefillParams& p[[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint c = tgid.x;
    const uint hv = tgid.y;
    const uint M = p.M;
    const uint dk = p.head_k_dim;
    const uint dv = p.head_v_dim;
    const uint Hk = max(1u, p.num_k_heads);
    const uint Hv = p.num_v_heads;
    const uint num_chunks = grain_div_ceil_u32(M, 64u);
    if (c >= num_chunks || hv >= Hv || M == 0u || dk == 0u || dv == 0u || dk > 128u || dv > 128u) {
        return;
    }

    const uint ratio = max(1u, Hv / Hk);
    const uint hk = hv / ratio;
    const uint t0 = c * 64u;
    const uint chunk_len = min(64u, M - t0);
    const uint num_k_halves = (dk > 64u) ? 2u : 1u;
    const uint num_v_halves = (dv > 64u) ? 2u : 1u;

    const ulong ch_idx = ulong(c) * ulong(Hv) + ulong(hv);
    device uchar* slab = wy_ws + ch_idx * ulong(GRAIN_GDN_WY_CHUNK_BYTES);
    device bfloat* ws_W  = reinterpret_cast<device bfloat*>(slab + kGdnWsOffW);
    device bfloat* ws_U0 = reinterpret_cast<device bfloat*>(slab + kGdnWsOffU0);
    device bfloat* ws_M  = reinterpret_cast<device bfloat*>(slab + kGdnWsOffM);
    device bfloat* ws_QG = reinterpret_cast<device bfloat*>(slab + kGdnWsOffQG);
    device bfloat* ws_KT = reinterpret_cast<device bfloat*>(slab + kGdnWsOffKT);
    device float*  ws_meta = reinterpret_cast<device float*>(slab + kGdnWsOffMeta);

    threadgroup GdnWyScratch u01;
    threadgroup bfloat tg_T[64 * 64]; // 8 KiB
    threadgroup float tg_G[64];
    threadgroup float tg_expG[64];
    threadgroup float tg_expTail[64];
    threadgroup float tg_beta[64];
    threadgroup uchar tg_valid[64];

    constexpr auto desc_nt = matmul2d_descriptor(
        64, 64, 64,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply);
    constexpr auto desc_nt_acc = matmul2d_descriptor(
        64, 64, 64,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_nt, execution_simdgroups<4>> op_nt;
    matmul2d<desc_nt_acc, execution_simdgroups<4>> op_nt_acc;

    auto tB0 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        u01.b.B0, dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, int(kGdnTgBStride)});
    auto tB1 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        u01.b.B1, dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, int(kGdnTgBStride)});
    auto tT  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_T, dextents<int32_t, 2>(64, 64));

    if (tid < 64u) {
        const bool is_valid = (tid < chunk_len) && (positions[t0 + tid] >= 0);
        tg_valid[tid] = is_valid ? 1u : 0u;
        if (is_valid) {
            const ulong g_idx = ulong(t0 + tid) * ulong(Hv) + ulong(hv);
            const float raw_d = decay_f32[g_idx];
            tg_G[tid] = (p.decay_is_log != 0u) ? min(raw_d, 0.0f) : log(max(raw_d, 1e-30f));
            tg_beta[tid] = beta_f32[g_idx];
        } else {
            tg_G[tid] = 0.0f;
            tg_beta[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float run = 0.0f;
        uint mask_lo = 0u, mask_hi = 0u;
        for (uint i = 0u; i < 64u; ++i) {
            run += tg_G[i];
            tg_G[i] = run;
            tg_expG[i] = exp(run);
            if (tg_valid[i] != 0u) {
                if (i < 32u) mask_lo |= (1u << i);
                else         mask_hi |= (1u << (i - 32u));
            }
        }
        const float G_end = tg_G[63];
        ws_meta[0] = tg_expG[63];
        reinterpret_cast<device uint*>(ws_meta)[1] = mask_lo;
        reinterpret_cast<device uint*>(ws_meta)[2] = mask_hi;
        for (uint i = 0u; i < 64u; ++i) {
            tg_expTail[i] = exp(G_end - tg_G[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool fast_128 = (dk == 128u) && ((p.qk_stride & 3u) == 0u);
    const bool fast_v128 = (dv == 128u) && ((p.v_stride & 3u) == 0u);

    // 1) Vectorized float4 load of Q & K, bank-conflict-free stride-68 TG,
    //    coalesced bfloat4 QG & KT, and KK + QK via BF16 NAX!
    {
        auto cKK = op_nt_acc.template get_destination_cooperative_tensor<decltype(tB0), decltype(tB0), float>();
        auto cQK = op_nt_acc.template get_destination_cooperative_tensor<decltype(tB1), decltype(tB0), float>();
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cKK.get_capacity(); ++i) {
            if (grain_ct_valid(cKK, i)) {
                cKK[i] = 0.0f;
                cQK[i] = 0.0f;
            }
        }

        for (uint k_half = 0u; k_half < 2u; ++k_half) {
            const uint k0 = k_half * 64u;
            const bool active_k = (k_half < num_k_halves);
            if (fast_128) {
                for (uint idx4 = tid; idx4 < 64u * 16u; idx4 += 128u) {
                    const uint r = idx4 >> 4u;
                    const uint lk = (idx4 & 15u) << 2u;
                    const uint d = k0 + lk;
                    float4 kv = float4(0.0f), qv = float4(0.0f);
                    if (tg_valid[r] != 0u) {
                        const ulong qk_off = grain_offset_2d(t0 + r, p.qk_stride, hk * dk + d);
                        kv = *reinterpret_cast<device const float4*>(K_f32 + qk_off);
                        qv = *reinterpret_cast<device const float4*>(Q_f32 + qk_off);
                    }
                    *reinterpret_cast<threadgroup bfloat4*>(u01.b.B0 + r * kGdnTgBStride + lk) = bfloat4(kv);
                    *reinterpret_cast<threadgroup bfloat4*>(u01.b.B1 + r * kGdnTgBStride + lk) = bfloat4(qv);
                    *reinterpret_cast<device bfloat4*>(ws_QG + r * 128u + d) = bfloat4(qv * tg_expG[r]);
                }
            } else {
                for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
                    const uint r = idx >> 6u;
                    const uint lk = idx & 63u;
                    const uint d = k0 + lk;
                    float kv = 0.0f, qv = 0.0f;
                    if (active_k && d < dk && tg_valid[r] != 0u) {
                        const ulong qk_off = grain_offset_2d(t0 + r, p.qk_stride, hk * dk + d);
                        kv = K_f32[qk_off];
                        qv = Q_f32[qk_off];
                    }
                    u01.b.B0[r * kGdnTgBStride + lk] = bfloat(kv);
                    u01.b.B1[r * kGdnTgBStride + lk] = bfloat(qv);
                    ws_QG[r * 128u + d] = bfloat(qv * tg_expG[r]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active_k) {
                op_nt_acc.run(tB0, tB0, cKK);
                op_nt_acc.run(tB1, tB0, cQK);
            }
            for (uint idx4 = tid; idx4 < 64u * 16u; idx4 += 128u) {
                const uint lk = idx4 >> 4u;
                const uint r0 = (idx4 & 15u) << 2u;
                const bfloat4 kt4(
                    bfloat(float(u01.b.B0[(r0 + 0u) * kGdnTgBStride + lk]) * tg_expTail[r0 + 0u]),
                    bfloat(float(u01.b.B0[(r0 + 1u) * kGdnTgBStride + lk]) * tg_expTail[r0 + 1u]),
                    bfloat(float(u01.b.B0[(r0 + 2u) * kGdnTgBStride + lk]) * tg_expTail[r0 + 2u]),
                    bfloat(float(u01.b.B0[(r0 + 3u) * kGdnTgBStride + lk]) * tg_expTail[r0 + 3u]));
                *reinterpret_cast<device bfloat4*>(ws_KT + (k0 + lk) * 64u + r0) = kt4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto cM_bf = op_nt_acc.template get_destination_cooperative_tensor<decltype(tB1), decltype(tB0), bfloat>();
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cQK.get_capacity(); ++i) {
            if (grain_ct_valid(cQK, i)) {
                const auto idx = cQK.get_multidimensional_index(i);
                const uint col = uint(idx[0]);
                const uint row = uint(idx[1]);
                cM_bf[i] = (col <= row) ? bfloat(cQK[i] * exp(tg_G[row] - tg_G[col])) : bfloat(0.0f);
            }
        }
        auto dev_M = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            ws_M, dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, 64});
        cM_bf.store(dev_M);

        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cKK.get_capacity(); ++i) {
            if (grain_ct_valid(cKK, i)) {
                const auto idx = cKK.get_multidimensional_index(i);
                const uint col = uint(idx[0]);
                const uint row = uint(idx[1]);
                float val = 0.0f;
                if (col < row) {
                    val = tg_beta[row] * exp(tg_G[row] - tg_G[col]) * cKK[i];
                } else if (col == row) {
                    val = 1.0f;
                }
                u01.F[row * 64u + col] = val;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) Exact FP32 4x16 block-recursive inversion T = (I + L)^{-1}
    gdn_invert_unit_lower_64x64(u01.F, tid, simd_id, lane);

    for (uint idx4 = tid; idx4 < 64u * 16u; idx4 += 128u) {
        reinterpret_cast<threadgroup bfloat4*>(tg_T)[idx4] =
            bfloat4(reinterpret_cast<threadgroup const float4*>(u01.F)[idx4]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto dev_W = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        ws_W, dextents<int32_t, 2>(128, 64), array<int32_t, 2>{1, 128});
    auto dev_U0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        ws_U0, dextents<int32_t, 2>(128, 64), array<int32_t, 2>{1, 128});

    // 3) W = T @ (diag(beta*exp(G)) @ K) -> hardware cW.store!
    for (uint k_half = 0u; k_half < 2u; ++k_half) {
        const uint k0 = k_half * 64u;
        if (k_half >= num_k_halves) {
            for (uint idx4 = tid; idx4 < 64u * 16u; idx4 += 128u) {
                const uint r = idx4 >> 4u;
                const uint c4 = idx4 & 15u;
                reinterpret_cast<device bfloat4*>(ws_W + r * 128u + k0)[c4] = bfloat4(bfloat(0.0f));
            }
            continue;
        }
        if (fast_128) {
            for (uint idx4 = tid; idx4 < 64u * 16u; idx4 += 128u) {
                const uint r = idx4 >> 4u;
                const uint lk = (idx4 & 15u) << 2u;
                float4 kv = float4(0.0f);
                if (tg_valid[r] != 0u) {
                    const ulong qk_off = grain_offset_2d(t0 + r, p.qk_stride, hk * dk + k0 + lk);
                    kv = *reinterpret_cast<device const float4*>(K_f32 + qk_off) * (tg_beta[r] * tg_expG[r]);
                }
                u01.b.B0[(lk + 0u) * kGdnTgBStride + r] = bfloat(kv.x);
                u01.b.B0[(lk + 1u) * kGdnTgBStride + r] = bfloat(kv.y);
                u01.b.B0[(lk + 2u) * kGdnTgBStride + r] = bfloat(kv.z);
                u01.b.B0[(lk + 3u) * kGdnTgBStride + r] = bfloat(kv.w);
            }
        } else {
            for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
                const uint r = idx >> 6u;
                const uint lk = idx & 63u;
                const uint d = k0 + lk;
                const float val = (d < dk && tg_valid[r] != 0u)
                    ? (K_f32[grain_offset_2d(t0 + r, p.qk_stride, hk * dk + d)] * tg_beta[r] * tg_expG[r])
                    : 0.0f;
                u01.b.B0[lk * kGdnTgBStride + r] = bfloat(val);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cW = op_nt.template get_destination_cooperative_tensor<decltype(tT), decltype(tB0), bfloat>();
        op_nt.run(tT, tB0, cW);
        auto mW = dev_W.template slice<64, 64>(int(k0), 0);
        cW.store(mW);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4) U0 = T @ (diag(beta) @ V) -> hardware cU0.store!
    for (uint v_half = 0u; v_half < 2u; ++v_half) {
        const uint v0 = v_half * 64u;
        if (v_half >= num_v_halves) {
            for (uint idx4 = tid; idx4 < 64u * 16u; idx4 += 128u) {
                const uint r = idx4 >> 4u;
                const uint c4 = idx4 & 15u;
                reinterpret_cast<device bfloat4*>(ws_U0 + r * 128u + v0)[c4] = bfloat4(bfloat(0.0f));
            }
            continue;
        }
        if (fast_v128) {
            for (uint idx4 = tid; idx4 < 64u * 16u; idx4 += 128u) {
                const uint r = idx4 >> 4u;
                const uint lv = (idx4 & 15u) << 2u;
                float4 vv = float4(0.0f);
                if (tg_valid[r] != 0u) {
                    const ulong v_off = grain_offset_2d(t0 + r, p.v_stride, hv * dv + v0 + lv);
                    vv = float4(*reinterpret_cast<device const bfloat4*>(V_bf16 + v_off)) * tg_beta[r];
                }
                u01.b.B0[(lv + 0u) * kGdnTgBStride + r] = bfloat(vv.x);
                u01.b.B0[(lv + 1u) * kGdnTgBStride + r] = bfloat(vv.y);
                u01.b.B0[(lv + 2u) * kGdnTgBStride + r] = bfloat(vv.z);
                u01.b.B0[(lv + 3u) * kGdnTgBStride + r] = bfloat(vv.w);
            }
        } else {
            for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
                const uint r = idx >> 6u;
                const uint lv = idx & 63u;
                const uint d = v0 + lv;
                const float val = (d < dv && tg_valid[r] != 0u)
                    ? (float(V_bf16[grain_offset_2d(t0 + r, p.v_stride, hv * dv + d)]) * tg_beta[r])
                    : 0.0f;
                u01.b.B0[lv * kGdnTgBStride + r] = bfloat(val);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cU0 = op_nt.template get_destination_cooperative_tensor<decltype(tT), decltype(tB0), bfloat>();
        op_nt.run(tT, tB0, cU0);
        auto mU0 = dev_U0.template slice<64, 64>(int(v0), 0);
        cU0.store(mU0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ===========================================================================
// Stage 2: gdn_prefill_chunk_wy_nax_fp32 — 12 KiB TG SRAM / Unbroken K=128
//          NAX + Register-Resident FP32 State S_t Across (div_ceil(dv,32), Hv)
// ===========================================================================
//
// Dispatch:
//   threadgroupsPerGrid   = (div_ceil(dv, 32), num_v_heads, 1)
//   threadsPerThreadgroup = (128, 1, 1) (requiredThreadsPerThreadgroup = 128)
[[kernel]] void gdn_prefill_chunk_wy_nax_fp32(
    device uchar* wy_ws              [[buffer(0)]], // Stage 1 workspace [num_chunks * Hv * 73792 B]
    device const int* positions      [[buffer(1)]], // [M] (< 0 => padded zero output)
    device const int* slot_ids       [[buffer(2)]], // [1]
    device float* state_pool         [[buffer(3)]], // [num_state_rows, state_row_stride_f32]
    device bfloat* Y_out             [[buffer(4)]], // [M, v_stride]
    constant GrainGdnPrefillParams& p[[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    (void)positions;
    const uint v_q = tgid.x;
    const uint hv = tgid.y;
    const uint M = p.M;
    const uint dk = p.head_k_dim;
    const uint dv = p.head_v_dim;
    const uint Hv = p.num_v_heads;
    const uint v0 = v_q * 32u;
    if (hv >= Hv || v0 >= dv || M == 0u || dk == 0u || dk > 128u || dv > 128u) {
        return;
    }
    const uint dv_cur = min(32u, dv - v0);

    const int slot = slot_ids[0];
    if (slot <= 0 || uint(slot) >= p.num_state_rows) {
        for (uint t = 0u; t < M; ++t) {
            if (tid < dv_cur) {
                Y_out[grain_offset_2d(t, p.v_stride, hv * dv + v0 + tid)] = bfloat(0.0f);
            }
        }
        return;
    }

    const ulong packed_stride = ulong(Hv) * ulong(dv) * ulong(dk);
    const ulong row_stride = (p.state_row_stride_f32 > 0u) ? ulong(p.state_row_stride_f32) : packed_stride;
    const ulong s_head_base = ulong(uint(slot)) * row_stride
                            + ulong(p.s_offset_f32)
                            + ulong(hv) * ulong(dv) * ulong(dk);

    // Strictly 12 KiB TG SRAM: contiguous tg_S [32, 128] (8 KiB) + tg_UT [32, 64] (4 KiB)
    threadgroup bfloat tg_S[32 * 128];  // 8 KiB: unbroken K=128 S_sub [32, 128]!
    threadgroup bfloat tg_UT[32 * 64];  // 4 KiB: U_sub^T [32, 64]

    constexpr auto desc_64x32_k128 = matmul2d_descriptor(
        64, 32, 128,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply);
    constexpr auto desc_64x32_k128_acc = matmul2d_descriptor(
        64, 32, 128,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_64x32_k64_acc = matmul2d_descriptor(
        64, 32, 64,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_32x64_k64_acc = matmul2d_descriptor(
        32, 64, 64,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<desc_64x32_k128, execution_simdgroups<4>> op_k128;
    matmul2d<desc_64x32_k128_acc, execution_simdgroups<4>> op_k128_acc;
    matmul2d<desc_64x32_k64_acc, execution_simdgroups<4>> op_k64_acc;
    matmul2d<desc_32x64_k64_acc, execution_simdgroups<4>> op_s_acc;

    auto tS_full = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_S, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
    auto tS0 = tS_full.template slice<64, 32>(0, 0);
    auto tS1 = tS_full.template slice<64, 32>(64, 0);
    auto tUT = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        tg_UT, dextents<int32_t, 2>(64, 32));

    auto dummy_kt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        reinterpret_cast<device bfloat*>(wy_ws + kGdnWsOffKT),
        dextents<int32_t, 2>(64, 128), array<int32_t, 2>{1, 64});
    auto dummy_sKT = dummy_kt.template slice<64, 64>(0, 0);
    auto cS0 = op_s_acc.template get_destination_cooperative_tensor<decltype(tUT), decltype(dummy_sKT), float>();
    auto cS1 = op_s_acc.template get_destination_cooperative_tensor<decltype(tUT), decltype(dummy_sKT), float>();

    const bool full_s_tile = (dv_cur == 32u && dk == 128u);
    if (full_s_tile) {
        auto dev_S = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            state_pool + s_head_base + ulong(v0) * ulong(dk),
            dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
        cS0.load(dev_S.template slice<64, 32>(0, 0));
        cS1.load(dev_S.template slice<64, 32>(64, 0));
    } else {
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cS0.get_capacity(); ++i) {
            if (grain_ct_valid(cS0, i)) {
                const auto idx = cS0.get_multidimensional_index(i);
                const uint lk = uint(idx[0]);
                const uint lv = uint(idx[1]);
                cS0[i] = (lv < dv_cur && lk < dk)
                    ? state_pool[s_head_base + ulong(v0 + lv) * ulong(dk) + ulong(lk)]
                    : 0.0f;
                cS1[i] = (lv < dv_cur && (64u + lk) < dk)
                    ? state_pool[s_head_base + ulong(v0 + lv) * ulong(dk) + ulong(64u + lk)]
                    : 0.0f;
            }
        }
    }

    auto dev_Y_full = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        Y_out + ulong(hv * dv + v0),
        dextents<int32_t, 2>(int(dv_cur), int(M)),
        array<int32_t, 2>{1, int(p.v_stride)});

    const uint num_chunks = grain_div_ceil_u32(M, 64u);
    const bool has_k1 = (dk > 64u);

    for (uint c = 0u; c < num_chunks; ++c) {
        const uint t0 = c * 64u;
        const uint chunk_len = min(64u, M - t0);
        const ulong ch_idx = ulong(c) * ulong(Hv) + ulong(hv);
        device uchar* slab = wy_ws + ch_idx * ulong(GRAIN_GDN_WY_CHUNK_BYTES);

        device bfloat* ws_W  = reinterpret_cast<device bfloat*>(slab + kGdnWsOffW);
        device bfloat* ws_U0 = reinterpret_cast<device bfloat*>(slab + kGdnWsOffU0);
        device bfloat* ws_M  = reinterpret_cast<device bfloat*>(slab + kGdnWsOffM);
        device bfloat* ws_QG = reinterpret_cast<device bfloat*>(slab + kGdnWsOffQG);
        device bfloat* ws_KT = reinterpret_cast<device bfloat*>(slab + kGdnWsOffKT);
        device const uint* ws_meta_u = reinterpret_cast<device const uint*>(slab + kGdnWsOffMeta);
        const float decay_end = *reinterpret_cast<device const float*>(slab + kGdnWsOffMeta);
        const uint mask_lo = ws_meta_u[1];
        const uint mask_hi = ws_meta_u[2];

        // 1) Hardware cooperative_tensor::store of FP32 cS0/cS1 -> contiguous bfloat tg_S [32, 128]!
        {
            auto cS_bf = op_s_acc.template get_destination_cooperative_tensor<decltype(tUT), decltype(dummy_sKT), bfloat>();
            GRAIN_UNROLL_FULL
            for (uint16_t i = 0; i < cS0.get_capacity(); ++i) {
                if (grain_ct_valid(cS0, i)) cS_bf[i] = bfloat(cS0[i]);
            }
            cS_bf.store(tS0);
            GRAIN_UNROLL_FULL
            for (uint16_t i = 0; i < cS1.get_capacity(); ++i) {
                if (grain_ct_valid(cS1, i)) cS_bf[i] = bfloat(cS1[i]);
            }
            cS_bf.store(tS1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto dev_W = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            ws_W, dextents<int32_t, 2>(128, 64), array<int32_t, 2>{1, 128});
        auto dev_U0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            ws_U0, dextents<int32_t, 2>(128, 64), array<int32_t, 2>{1, 128});
        auto dev_QG = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            ws_QG, dextents<int32_t, 2>(128, 64), array<int32_t, 2>{1, 128});
        auto dev_M = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            ws_M, dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, 64});
        auto dev_KT = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            ws_KT, dextents<int32_t, 2>(64, 128), array<int32_t, 2>{1, 64});

        // 2) Unbroken K=128 U_sub = U0_sub - W @ S_sub^T!
        {
            auto sW = dev_W.template slice<128, 64>(0, 0);
            auto cU_bf = op_k128_acc.template get_destination_cooperative_tensor<decltype(sW), decltype(tS_full), bfloat>();
            cU_bf.load(dev_U0.template slice<32, 64>(int(v0), 0));
            auto cU = op_k128_acc.template get_destination_cooperative_tensor<decltype(sW), decltype(tS_full), float>();
            GRAIN_UNROLL_FULL
            for (uint16_t i = 0; i < cU.get_capacity(); ++i) {
                if (grain_ct_valid(cU, i)) cU[i] = -float(cU_bf[i]);
            }
            op_k128_acc.run(sW, tS_full, cU);
            GRAIN_UNROLL_FULL
            for (uint16_t i = 0; i < cU.get_capacity(); ++i) {
                if (grain_ct_valid(cU, i)) {
                    const auto idx = cU.get_multidimensional_index(i);
                    tg_UT[uint(idx[0]) * 64u + uint(idx[1])] = bfloat(-cU[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3) Unbroken K=128 Y_sub = QG @ S_sub^T + M_causal @ U_sub -> hardware cY_bf.store!
        {
            auto sQG = dev_QG.template slice<128, 64>(0, 0);
            auto cY = op_k128.template get_destination_cooperative_tensor<decltype(sQG), decltype(tS_full), float>();
            op_k128.run(sQG, tS_full, cY);
            auto sM = dev_M.template slice<64, 64>(0, 0);
            op_k64_acc.run(sM, tUT, cY);

            if (chunk_len == 64u && dv_cur == 32u && mask_lo == 0xFFFFFFFFu && mask_hi == 0xFFFFFFFFu) {
                auto cY_bf = op_k128.template get_destination_cooperative_tensor<decltype(sQG), decltype(tS_full), bfloat>();
                GRAIN_UNROLL_FULL
                for (uint16_t i = 0; i < cY.get_capacity(); ++i) {
                    if (grain_ct_valid(cY, i)) cY_bf[i] = bfloat(cY[i]);
                }
                auto mY = dev_Y_full.template slice<32, 64>(0, int(t0));
                cY_bf.store(mY);
            } else {
                GRAIN_UNROLL_FULL
                for (uint16_t i = 0; i < cY.get_capacity(); ++i) {
                    if (grain_ct_valid(cY, i)) {
                        const auto idx = cY.get_multidimensional_index(i);
                        const uint lv = uint(idx[0]);
                        const uint r = uint(idx[1]);
                        if (r < chunk_len && lv < dv_cur) {
                            const uint bit = (r < 32u) ? ((mask_lo >> r) & 1u) : ((mask_hi >> (r - 32u)) & 1u);
                            Y_out[grain_offset_2d(t0 + r, p.v_stride, hv * dv + v0 + lv)] =
                                (bit != 0u) ? bfloat(cY[i]) : bfloat(0.0f);
                        }
                    }
                }
            }
        }

        // 4) Exact FP32 register-resident state update: S = decay_end * S + U_sub^T @ K_scaled
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cS0.get_capacity(); ++i) {
            if (grain_ct_valid(cS0, i)) {
                cS0[i] *= decay_end;
                cS1[i] *= decay_end;
            }
        }
        auto sKT0 = dev_KT.template slice<64, 64>(0, 0);
        op_s_acc.run(tUT, sKT0, cS0);
        if (has_k1) {
            auto sKT1 = dev_KT.template slice<64, 64>(0, 64);
            op_s_acc.run(tUT, sKT1, cS1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write final FP32 state S_sub [dv_cur, dk] back to state_pool ONCE!
    if (full_s_tile) {
        auto dev_S = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            state_pool + s_head_base + ulong(v0) * ulong(dk),
            dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
        cS0.store(dev_S.template slice<64, 32>(0, 0));
        cS1.store(dev_S.template slice<64, 32>(64, 0));
    } else {
        GRAIN_UNROLL_FULL
        for (uint16_t i = 0; i < cS0.get_capacity(); ++i) {
            if (grain_ct_valid(cS0, i)) {
                const auto idx = cS0.get_multidimensional_index(i);
                const uint lk = uint(idx[0]);
                const uint lv = uint(idx[1]);
                if (lv < dv_cur && lk < dk) {
                    state_pool[s_head_base + ulong(v0 + lv) * ulong(dk) + ulong(lk)] = cS0[i];
                }
                if (lv < dv_cur && (64u + lk) < dk) {
                    state_pool[s_head_base + ulong(v0 + lv) * ulong(dk) + ulong(64u + lk)] = cS1[i];
                }
            }
        }
    }
}

// ===========================================================================
// Stage 3 (Optional): gdn_gated_rmsnorm_bf16 — Vectorized Per-Head Gated RMSNorm
// ===========================================================================
[[kernel]] void gdn_gated_rmsnorm_bf16(
    device bfloat* Y_io              [[buffer(0)]], // [M, v_stride] in-place
    device const bfloat* Z_gate_bf16 [[buffer(1)]], // [M, v_stride]
    device const float* norm_w_f32   [[buffer(2)]], // [dv]
    device const int* positions      [[buffer(3)]], // [M]
    device const int* slot_ids       [[buffer(4)]], // [1]
    constant GrainGdnPrefillParams& p[[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint hv = tgid.x;
    const uint t = tgid.y * 4u + simd_id;
    const uint dv = p.head_v_dim;
    if (hv >= p.num_v_heads || t >= p.M || dv == 0u) {
        return;
    }

    const ulong base = grain_offset_2d(t, p.v_stride, hv * dv);
    const int slot = slot_ids[0];
    if (slot <= 0 || uint(slot) >= p.num_state_rows || positions[t] < 0) {
        if (dv == 128u) {
            reinterpret_cast<device bfloat4*>(Y_io + base)[lane] = bfloat4(bfloat(0.0f));
        } else {
            for (uint d = lane; d < dv; d += 32u) Y_io[base + d] = bfloat(0.0f);
        }
        return;
    }

    if (dv == 128u) {
        const float4 yv = float4(reinterpret_cast<device const bfloat4*>(Y_io + base)[lane]);
        const float sq = dot(yv, yv);
        const float inv_rms = rsqrt(simd_sum(sq) / 128.0f + p.rms_eps);
        const float4 nw = reinterpret_cast<device const float4*>(norm_w_f32)[lane];
        const float4 zv = float4(reinterpret_cast<device const bfloat4*>(Z_gate_bf16 + base)[lane]);
        float4 g;
        if (p.gate_mode == 0u) {
            g = float4(gdn_prefill_sigmoid_f32(zv.x), gdn_prefill_sigmoid_f32(zv.y),
                       gdn_prefill_sigmoid_f32(zv.z), gdn_prefill_sigmoid_f32(zv.w));
        } else {
            g = zv * float4(gdn_prefill_sigmoid_f32(zv.x), gdn_prefill_sigmoid_f32(zv.y),
                            gdn_prefill_sigmoid_f32(zv.z), gdn_prefill_sigmoid_f32(zv.w));
        }
        reinterpret_cast<device bfloat4*>(Y_io + base)[lane] = bfloat4((yv * inv_rms) * nw * g);
        return;
    }

    float sq = 0.0f;
    for (uint d = lane; d < dv; d += 32u) {
        const float yv = float(Y_io[base + d]);
        sq = fma(yv, yv, sq);
    }
    const float inv_rms = rsqrt(simd_sum(sq) / float(dv) + p.rms_eps);
    for (uint d = lane; d < dv; d += 32u) {
        const float yv = float(Y_io[base + d]) * inv_rms * norm_w_f32[d];
        const float zv = float(Z_gate_bf16[base + d]);
        const float g = (p.gate_mode == 0u)
            ? gdn_prefill_sigmoid_f32(zv)
            : (zv * gdn_prefill_sigmoid_f32(zv));
        Y_io[base + d] = bfloat(yv * g);
    }
}
